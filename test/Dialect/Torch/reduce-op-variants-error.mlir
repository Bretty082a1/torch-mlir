// RUN: torch-mlir-opt -torch-reduce-op-variants  -verify-diagnostics -split-input-file %s

// -----

func.func @convert_to_value_semantic_tensors_list( %list: !torch.list<tensor>) -> !torch.tensor {
  %int1 = torch.constant.int 1
  // expected-error@+1 {{failed to legalize operation 'torch.aten.cat' that was explicitly marked illegal}}
  %ret = torch.aten.cat %list, %int1 : !torch.list<tensor>, !torch.int -> !torch.tensor
  return %ret : !torch.tensor
}

// -----

func.func @convert_to_value_semantic_tensors_optional(%tensor_optional: !torch.optional<tensor>,
                                                 %t: !torch.tensor,
                                                 %training: !torch.bool,
                                                 %cudnn_enable: !torch.bool,
                                                 %f : !torch.float) -> !torch.tensor {
    // expected-error@+1 {{failed to legalize operation 'torch.aten.batch_norm' that was explicitly marked illegal}}
    %ret = torch.aten.batch_norm %t, %tensor_optional, %tensor_optional, %tensor_optional,
              %tensor_optional, %training, %f, %f, %cudnn_enable:
              !torch.tensor, !torch.optional<tensor>, !torch.optional<tensor>,
              !torch.optional<tensor>, !torch.optional<tensor>,
              !torch.bool, !torch.float, !torch.float, !torch.bool -> !torch.tensor
    return %ret: !torch.tensor
}

// -----

func.func @collective_requires_mutable(%input: !torch.vtensor<[4,4],f32>) -> !torch.vtensor<[4,4],f32> {
  %sum = torch.constant.str "sum"
  %group = torch.constant.str "test_group"
  // expected-error @+2 {{mutable collective requires mutable tensors or functionalized FX import}}
  // expected-error @+1 {{failed to legalize operation}}
  %result = "torch._c10d_functional.all_reduce_"(%input, %sum, %group) : (!torch.vtensor<[4,4],f32>, !torch.str, !torch.str) -> !torch.vtensor<[4,4],f32>
  return %result : !torch.vtensor<[4,4],f32>
}

// -----

func.func @collective_coalesced_inplace_alias(%input: !torch.tensor<[?,4],f32>) -> !torch.list<tensor> {
  %sum = torch.constant.str "sum"
  %group = torch.constant.str "test_group"
  %list = torch.prim.ListConstruct %input, %input : (!torch.tensor<[?,4],f32>, !torch.tensor<[?,4],f32>) -> !torch.list<tensor>
  // expected-error @+2 {{in-place coalesced collective requires inputs with distinct storage; aliased inputs have backend-dependent semantics}}
  // expected-error @+1 {{failed to legalize operation}}
  %result = "torch._c10d_functional.all_reduce_coalesced_"(%list, %sum, %group) : (!torch.list<tensor>, !torch.str, !torch.str) -> !torch.list<tensor>
  return %result : !torch.list<tensor>
}
