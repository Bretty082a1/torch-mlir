# Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
# Also available under a BSD-style license. See LICENSE.

from typing import Optional, Union, Dict, Tuple, Any, Callable
from packaging import version
from dataclasses import dataclass

import threading
import warnings

import torch
import torch.export
import torch.nn as nn
from torch.export import ExportedProgram

from .extras.fx_importer import FxImporter, FxImporterHooks
from . import ir
from .dialects import torch as torch_d
from .extras.fx_decomp_util import get_decomposition_table
from .compiler_utils import (
    OutputType,
    run_pipeline_with_repro_report,
    lower_mlir_module,
    BackendLoweringOptions,
)


@dataclass
class FxImportOptions:
    """Options for FX graph import and lowering."""

    extra_library_file_name: Optional[str] = None
    backend_legal_ops: Optional[list[str]] = None


def _module_lowering(
    verbose,
    enable_ir_printing,
    output_type,
    torch_mod=None,
    fx_import_options: Optional[FxImportOptions] = None,
    backend_options: Optional[BackendLoweringOptions] = None,
):
    # 兼容 torch_npu 的旧三参数调用；torch-mlir 新增独立的 IR 打印参数后，
    # 在这里补齐参数，避免要求 torch_npu 同步修改调用接口。
    if torch_mod is None:
        torch_mod = output_type
        output_type = enable_ir_printing
        enable_ir_printing = verbose

    if fx_import_options is None:
        fx_import_options = FxImportOptions()

    if backend_options is None:
        backend_options = BackendLoweringOptions()

    if verbose:
        print("\n====================")
        print("TorchFX IR")
        print(torch_mod)

    if output_type == OutputType.RAW:
        return torch_mod
    # TODO: pass extra_library_file_name by caller

    backend_legal_op_arg_str = ""
    if fx_import_options.backend_legal_ops is not None:
        if not len(fx_import_options.backend_legal_ops) == 0:
            backend_legal_op_arg_str = "backend-legal-ops=" + ",".join(
                fx_import_options.backend_legal_ops
            )

    if fx_import_options.extra_library_file_name is None:
        extra_library_file_name = ""
    else:
        extra_library_file_name = fx_import_options.extra_library_file_name
    option_string = (
        "{"
        + backend_legal_op_arg_str
        + " extra-library="
        + extra_library_file_name
        + "}"
    )

    run_pipeline_with_repro_report(
        torch_mod,
        f"builtin.module(func.func(torch-match-quantized-custom-ops), torchdynamo-export-to-torch-backend-pipeline{option_string})",
        "Lowering TorchFX IR -> Torch Backend IR",
        enable_ir_printing=enable_ir_printing,
    )
    return lower_mlir_module(verbose, output_type, torch_mod, backend_options)


# Export functionalization rules for aliasing c10d collective variants.
def _collective_update(ctx, original, replacement):
    ctx.replace(original, replacement)
    ctx.commit_update(original)
    ctx.sync(original)
    # Return the same functional wrapper to preserve the operator's aliasing
    # contract, rather than wrapping a new tensor with unrelated storage.
    return original


def _collective_all_reduce(ctx, input, reduce_op, group_name):
    value = ctx.unwrap_tensors(input)
    with ctx.redispatch_to_next():
        result = torch.ops._c10d_functional.all_reduce(value, reduce_op, group_name)
    return _collective_update(ctx, input, result)


def _collective_all_reduce_coalesced(ctx, inputs, reduce_op, group_name):
    # Read every input before updating any alias. Native backends differ for
    # repeated/overlapping storage: some snapshot the whole list, while others
    # submit in-place reductions sequentially on that same storage.
    values = ctx.unwrap_tensors(inputs)
    for index, value in enumerate(values):
        if any(torch._C._is_alias_of(value, previous) for previous in values[:index]):
            raise ValueError(
                "all_reduce_coalesced_ inputs must have distinct storage: "
                "shared storage has backend-dependent alias semantics"
            )
    with ctx.redispatch_to_next():
        results = torch.ops._c10d_functional.all_reduce_coalesced(
            values, reduce_op, group_name
        )
    for original, replacement in zip(inputs, results):
        _collective_update(ctx, original, replacement)
    return inputs


def _collective_broadcast(ctx, input, src, group_name):
    value = ctx.unwrap_tensors(input)
    with ctx.redispatch_to_next():
        result = torch.ops._c10d_functional.broadcast(value, src, group_name)
    return _collective_update(ctx, input, result)


def _collective_all_gather_out(ctx, input, group_size, group_name, *, out):
    value = ctx.unwrap_tensors(input)
    with ctx.redispatch_to_next():
        result = torch.ops._c10d_functional.all_gather_into_tensor(
            value, group_size, group_name
        )
    return _collective_update(ctx, out, result)


_COLLECTIVE_RULES = {
    "all_reduce_": _collective_all_reduce,
    "all_reduce_coalesced_": _collective_all_reduce_coalesced,
    "broadcast_": _collective_broadcast,
    "all_gather_into_tensor_out": _collective_all_gather_out,
}
_COLLECTIVE_REGISTERED = set()
_COLLECTIVE_REGISTRATION_LOCK = threading.Lock()


def _register_collective_functionalization(program: torch.export.ExportedProgram) -> bool:
    """Register rules needed by ``program``; return whether it needs functionalization.

    The caller must subsequently run ``program.run_decompositions(...)``, even
    with an empty decomposition table. The returned ExportedProgram's mutation
    output specifications remain part of its calling convention.
    """
    required = set()
    for module in program.graph_module.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        for node in module.graph.nodes:
            if node.op != "call_function" or not isinstance(
                node.target, torch._ops.OpOverload
            ):
                continue
            namespace, name = node.target._schema.name.split("::", 1)
            if namespace == "_c10d_functional" and name in _COLLECTIVE_RULES:
                required.add(name)
    if not required:
        return False

    with _COLLECTIVE_REGISTRATION_LOCK:
        for name in sorted(required):
            op = getattr(torch.ops._c10d_functional, name).default
            if op in _COLLECTIVE_REGISTERED:
                continue
            # A newer PyTorch or another extension may already provide a rule.
            # Preserve that registration instead of overriding the dispatcher.
            if not op.has_kernel_for_dispatch_key(torch._C.DispatchKey.Functionalize):
                op.py_functionalize_impl(_COLLECTIVE_RULES[name])
            _COLLECTIVE_REGISTERED.add(op)
    return True


def export_and_import(
    f: Union[nn.Module, ExportedProgram],
    *args,
    output_type: Union[str, OutputType] = OutputType.RAW,
    fx_importer: Optional[FxImporter] = None,
    dynamic_shapes: Optional[Union[Dict[str, Any], Tuple[Any]]] = None,
    strict: bool = False,
    experimental_support_mutation: bool = False,
    import_symbolic_shape_expressions: bool = False,
    hooks: Optional[FxImporterHooks] = None,
    decomposition_table: Optional[Dict[torch._ops.OperatorBase, Callable]] = None,
    func_name: str = "main",
    enable_graph_printing: bool = False,
    verbose: bool = False,
    enable_ir_printing: bool = False,
    backend_legal_ops: Optional[list[str]] = None,
    allow_non_finites: bool = True,
    **kwargs,
):
    context = ir.Context()
    torch_d.register_dialect(context)

    if fx_importer is None:
        fx_importer = FxImporter(context=context, hooks=hooks)
    if isinstance(f, ExportedProgram):
        prog = f
    else:
        # pytorch 2.1 or lower doesn't have `dyanmic_shapes` keyword argument in torch.export
        if version.Version(torch.__version__) >= version.Version("2.2.0"):
            prog = torch.export.export(
                f, args, kwargs, dynamic_shapes=dynamic_shapes, strict=strict
            )
        else:
            prog = torch.export.export(f, args, kwargs)
    if decomposition_table is None:
        decomposition_table = get_decomposition_table(backend_legal_ops)
    # Aliasing c10d variants need genuine PyTorch functionalization so that
    # updates to user inputs/buffers are recorded in the ExportedProgram ABI.
    has_mutable_collective = _register_collective_functionalization(prog)
    if decomposition_table or has_mutable_collective:
        prog = prog.run_decompositions(decomposition_table or {})
    if (
        not experimental_support_mutation
        and (
            prog.graph_signature.user_inputs_to_mutate
            or prog.graph_signature.buffers_to_mutate
        )
        # A caller may already have functionalized the program. Its collective
        # nodes then have no alias annotations, but mutation outputs still need
        # to be preserved by the importer.
        and any(
            node.op == "call_function"
            and isinstance(node.target, torch._ops.OpOverload)
            and node.target._schema.name.startswith("_c10d_functional::")
            for module in prog.graph_module.modules()
            if isinstance(module, torch.fx.GraphModule)
            for node in module.graph.nodes
        )
    ):
        raise ValueError(
            "Collective functionalization updates user inputs or buffers; "
            "set experimental_support_mutation=True to preserve these updates "
            "with mutation-aware import."
        )
    if enable_graph_printing:
        prog.graph_module.print_readable()
    if experimental_support_mutation:
        if torch.__version__ < "2.3.0.dev20240207":
            warnings.warn("Mutable program import only supported on PyTorch 2.3+")
        fx_importer.import_program(
            prog,
            func_name=func_name,
            import_symbolic_shape_expressions=import_symbolic_shape_expressions,
        )
    else:
        fx_importer.import_frozen_program(
            prog,
            func_name=func_name,
            import_symbolic_shape_expressions=import_symbolic_shape_expressions,
        )

    fx_import_options = FxImportOptions(backend_legal_ops=backend_legal_ops)
    backend_options = BackendLoweringOptions(allow_non_finites=allow_non_finites)

    return _module_lowering(
        verbose,
        enable_ir_printing,
        OutputType.get(output_type),
        fx_importer.module,
        fx_import_options=fx_import_options,
        backend_options=backend_options,
    )


def stateless_fx_import(
    gm: torch.fx.GraphModule,
    output_type: Union[str, OutputType] = OutputType.RAW,
    fx_importer: Optional[FxImporter] = None,
    hooks: Optional[FxImporterHooks] = None,
    model_name: str = "main",
    enable_graph_printing: bool = False,
    verbose: bool = False,
    enable_ir_printing: bool = False,
    backend_legal_ops: Optional[list[str]] = None,
    allow_non_finites: bool = True,
):
    if enable_graph_printing:
        gm.print_readable()
    context = ir.Context()
    torch_d.register_dialect(context)
    if fx_importer is None:
        fx_importer = FxImporter(context=context, hooks=hooks)
    fx_importer.import_stateless_graph(gm.graph, func_name=model_name)

    fx_import_options = FxImportOptions(backend_legal_ops=backend_legal_ops)
    backend_options = BackendLoweringOptions(allow_non_finites=allow_non_finites)

    return _module_lowering(
        verbose,
        enable_ir_printing,
        OutputType.get(output_type),
        fx_importer.module,
        fx_import_options=fx_import_options,
        backend_options=backend_options,
    )
