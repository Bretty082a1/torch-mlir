//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Also available under a BSD-style license. See LICENSE.
//
//===----------------------------------------------------------------------===//

#include "PopulatePatterns.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/Utils/Utils.h"

#include <algorithm>
#include <limits>

using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::Torch;
using namespace mlir::torch::torch_to_stablehlo;

namespace {

struct CollectiveGroup {
  SmallVector<int64_t> ranks;
  int64_t size() const { return ranks.size(); }
  DenseIntElementsAttr attribute(OpBuilder &builder) const {
    return DenseIntElementsAttr::get(
        RankedTensorType::get({1, size()}, builder.getI64Type()), ranks);
  }
};

FailureOr<CollectiveGroup> resolveGroup(Operation *op, Value groupNameValue,
                                        Value groupSizeValue = {}) {
  int64_t requestedSize = 0;
  if (groupSizeValue &&
      (!matchPattern(groupSizeValue, m_TorchConstantInt(&requestedSize)) ||
       requestedSize <= 0)) {
    op->emitError("requires a positive constant group_size");
    return failure();
  }
  std::string groupName;
  if (!matchPattern(groupNameValue, m_TorchConstantStr(groupName))) {
    op->emitError("requires a constant group_name");
    return failure();
  }
  // A process-group lookup key is not a replica list. Resolve the name
  // explicitly, without silently interpreting an unknown name as world.
  auto function = op->getParentOfType<func::FuncOp>();
  auto groups =
      function->getAttrOfType<DictionaryAttr>("torch.distributed_group_ranks");
  auto ranks = groups
                   ? dyn_cast_or_null<DenseI64ArrayAttr>(groups.get(groupName))
                   : DenseI64ArrayAttr();
  if (!ranks) {
    op->emitError("requires explicit rank metadata for group_name '")
        << groupName << "' in function attribute torch.distributed_group_ranks";
    return failure();
  }
  if (groupSizeValue && ranks.size() != requestedSize) {
    op->emitError("group_size does not match resolved rank count");
    return failure();
  }
  auto worldSize =
      function->getAttrOfType<IntegerAttr>("torch.distributed_world_size");
  if (!worldSize || !worldSize.getType().isSignlessInteger(64) ||
      worldSize.getInt() <= 0) {
    op->emitError("requires a positive i64 torch.distributed_world_size "
                  "function attribute");
    return failure();
  }
  if (worldSize.getInt() != static_cast<int64_t>(ranks.size())) {
    op->emitError("only a full-world group is supported: group_size "
                  "must equal torch.distributed_world_size");
    return failure();
  }
  for (auto [index, rank] : llvm::enumerate(ranks.asArrayRef()))
    if (rank != static_cast<int64_t>(index)) {
      op->emitError("only a contiguous full-world rank group [0, ..., "
                    "group_size-1] is supported");
      return failure();
    }
  return CollectiveGroup{SmallVector<int64_t>(ranks.asArrayRef())};
}

LogicalResult checkTensorTypes(Operation *op, RankedTensorType input,
                               RankedTensorType result,
                               bool rankAtLeastOne = false) {
  if (!input || !result || (rankAtLeastOne && input.getRank() == 0))
    return op->emitError(rankAtLeastOne
                             ? "requires ranked tensors of rank at least one"
                             : "requires ranked tensors");
  if (input.getRank() != result.getRank())
    return op->emitError("input and result ranks must match");
  if (input.getElementType() != result.getElementType())
    return op->emitError("input and result element types must match");
  return success();
}

LogicalResult checkSameDimensions(Operation *op, RankedTensorType input,
                                  RankedTensorType result, int64_t start = 0) {
  for (int64_t i = start; i < input.getRank(); ++i) {
    // These dimensions are preserved at runtime. A more specific result type
    // would require a guard which this conversion does not introduce. This
    // also catches a zero-sized native primitive all_to_all result incorrectly
    // presented as a shape-preserving equal-size exchange.
    if (input.isDynamicDim(i) && !result.isDynamicDim(i))
      return op->emitError(
          "cannot narrow a preserved dynamic input dimension to a static "
          "result dimension without a runtime check; check FX shape metadata");
    if (!input.isDynamicDim(i) && !result.isDynamicDim(i) &&
        input.getDimSize(i) != result.getDimSize(i))
      return op->emitError(
          start ? "input and result trailing dimensions must match"
                : "input and result dimensions must match");
  }
  return success();
}

FailureOr<std::string> getReduction(Operation *op, Value reduceOp,
                                    Type elementType) {
  std::string reduction;
  if (!matchPattern(reduceOp, m_TorchConstantStr(reduction))) {
    op->emitError("requires a constant reduce_op");
    return failure();
  }
  // PyTorch uses product/band/bor/bxor, while XLA's public wrappers also use
  // mul/and/or. Normalize these spellings to one reducer implementation.
  if (reduction == "product" || reduction == "mul")
    reduction = "prod";
  else if (reduction == "and")
    reduction = "band";
  else if (reduction == "or")
    reduction = "bor";
  else if (reduction == "xor")
    reduction = "bxor";
  if (reduction != "sum" && reduction != "prod" && reduction != "min" &&
      reduction != "max" && reduction != "avg" && reduction != "band" &&
      reduction != "bor" && reduction != "bxor") {
    op->emitError("unsupported reduce_op '") << reduction << "'";
    return failure();
  }
  if (reduction == "avg" && !isa<mlir::FloatType>(elementType)) {
    op->emitError("avg reduction requires a floating-point element type");
    return failure();
  }
  if ((reduction == "min" || reduction == "max") &&
      isa<ComplexType>(elementType)) {
    op->emitError("min and max reductions do not support complex elements");
    return failure();
  }
  if ((reduction == "band" || reduction == "bor" || reduction == "bxor") &&
      !isa<IntegerType>(elementType)) {
    op->emitError(
        "bitwise reductions require an integer or boolean element type");
    return failure();
  }
  return reduction;
}

Operation *createReduction(ConversionPatternRewriter &rewriter, Location loc,
                           StringRef operationName, Value input,
                           RankedTensorType resultType,
                           const CollectiveGroup &group, StringRef reduction,
                           bool scatter) {
  OperationState state(loc, operationName);
  state.addOperands(input);
  state.addTypes(resultType);
  state.addAttribute("replica_groups", group.attribute(rewriter));
  if (scatter)
    state.addAttribute("scatter_dimension", rewriter.getI64IntegerAttr(0));
  state.addRegion();
  Operation *collective = rewriter.create(state);
  OpBuilder::InsertionGuard guard(rewriter);
  auto scalarType = RankedTensorType::get({}, resultType.getElementType());
  Block *body = rewriter.createBlock(&collective->getRegion(0), {},
                                     {scalarType, scalarType}, {loc, loc});
  StringRef reducer = stablehlo::AddOp::getOperationName();
  if (reduction == "prod")
    reducer = stablehlo::MulOp::getOperationName();
  else if (reduction == "min")
    reducer = stablehlo::MinOp::getOperationName();
  else if (reduction == "max")
    reducer = stablehlo::MaxOp::getOperationName();
  if (reduction == "band")
    reducer = stablehlo::AndOp::getOperationName();
  else if (reduction == "bor")
    reducer = stablehlo::OrOp::getOperationName();
  else if (reduction == "bxor")
    reducer = stablehlo::XorOp::getOperationName();
  else if (resultType.getElementType().isInteger(1))
    reducer = (reduction == "prod" || reduction == "min")
                  ? stablehlo::AndOp::getOperationName()
                  : stablehlo::OrOp::getOperationName();
  OperationState reducerState(loc, reducer);
  reducerState.addOperands(body->getArguments());
  reducerState.addTypes(scalarType);
  Value value = rewriter.create(reducerState)->getResult(0);
  stablehlo::ReturnOp::create(rewriter, loc, value);
  return collective;
}

Value divideAverage(ConversionPatternRewriter &rewriter, Location loc,
                    Value reduced, int64_t groupSize) {
  auto type = cast<RankedTensorType>(reduced.getType());
  auto elementType = cast<mlir::FloatType>(type.getElementType());
  auto scalarType = RankedTensorType::get({}, elementType);
  Value scalar = stablehlo::ConstantOp::create(
      rewriter, loc,
      DenseElementsAttr::get(
          scalarType,
          ArrayRef<Attribute>{rewriter.getFloatAttr(elementType, groupSize)}));
  Value denominator;
  if (type.hasStaticShape()) {
    denominator = stablehlo::BroadcastInDimOp::create(
        rewriter, loc, type, scalar, rewriter.getDenseI64ArrayAttr({}));
  } else {
    // Derive the broadcast shape from the runtime collective result. This
    // neither specializes unknown dimensions nor introduces a fixed bound.
    auto vectorType = RankedTensorType::get({1}, rewriter.getI32Type());
    SmallVector<Value> dimensions;
    for (int64_t i = 0; i < type.getRank(); ++i) {
      Value size =
          stablehlo::GetDimensionSizeOp::create(rewriter, loc, reduced, i);
      dimensions.push_back(
          stablehlo::ReshapeOp::create(rewriter, loc, vectorType, size));
    }
    Value shape =
        stablehlo::ConcatenateOp::create(rewriter, loc, dimensions, 0);
    denominator = stablehlo::DynamicBroadcastInDimOp::create(
        rewriter, loc, type, scalar, shape, rewriter.getDenseI64ArrayAttr({}));
  }
  return stablehlo::DivOp::create(rewriter, loc, reduced, denominator);
}

class ConvertAllGatherIntoTensor
    : public ConvertAtenOp<C10dFunctionalAllGatherIntoTensorOp> {
public:
  using ConvertAtenOp::ConvertAtenOp;

  LogicalResult
  matchAndRewrite(C10dFunctionalAllGatherIntoTensorOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto group = resolveGroup(op, op.getGroupName(), op.getGroupSize());
    if (failed(group))
      return failure();
    int64_t groupSize = group->size();

    auto inputType = dyn_cast<RankedTensorType>(adaptor.getInput().getType());
    auto resultType = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getResult().getType()));
    if (!inputType || !resultType || inputType.getRank() < 1)
      return op.emitError("requires ranked tensors of rank at least one");
    if (inputType.getRank() != resultType.getRank())
      return op.emitError("input and result ranks must match");
    if (inputType.getElementType() != resultType.getElementType())
      return op.emitError("input and result element types must match");
    // Dynamic dimensions remain dynamic; their relationship is expressed by
    // all_gather itself. Do not perform arithmetic on ShapedType::kDynamic or
    // narrow a dynamic input using a result type without a runtime guard.
    if (failed(checkSameDimensions(op, inputType, resultType, 1)))
      return failure();
    if (inputType.isDynamicDim(0) && !resultType.isDynamicDim(0))
      return op.emitError("cannot narrow a dynamic gather dimension to a "
                          "static result dimension without a runtime check");
    if (!inputType.isDynamicDim(0)) {
      int64_t inputDim = inputType.getDimSize(0);
      if (inputDim > std::numeric_limits<int64_t>::max() / groupSize)
        return op.emitError("all-gather result dimension overflows int64");
      if (!resultType.isDynamicDim(0) &&
          resultType.getDimSize(0) != inputDim * groupSize)
        return op.emitError(
            "result leading dimension must equal input dimension times "
            "group_size");
    }
    // Synchronous all_gather consumes the communication before returning its
    // tensor. The StableHLO op has conservative memory effects; do not attach
    // Pure or replace it with local concatenation, even for unused results.
    OperationState state(op.getLoc(),
                         stablehlo::AllGatherOp::getOperationName());
    state.addOperands(adaptor.getInput());
    state.addTypes(resultType);
    state.addAttribute("all_gather_dim", rewriter.getI64IntegerAttr(0));
    state.addAttribute("replica_groups", group->attribute(rewriter));
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }
};

class ConvertAllReduce : public ConvertAtenOp<C10dFunctionalAllReduceOp> {
public:
  using ConvertAtenOp::ConvertAtenOp;

  LogicalResult
  matchAndRewrite(C10dFunctionalAllReduceOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto group = resolveGroup(op, op.getGroupName());
    if (failed(group))
      return failure();
    auto inputType = dyn_cast<RankedTensorType>(adaptor.getInput().getType());
    auto resultType = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getResult().getType()));
    if (failed(checkTensorTypes(op, inputType, resultType)) ||
        failed(checkSameDimensions(op, inputType, resultType)))
      return failure();
    auto reduction =
        getReduction(op, op.getReduceOp(), inputType.getElementType());
    if (failed(reduction))
      return failure();
    Value result = createReduction(rewriter, op.getLoc(),
                                   stablehlo::AllReduceOp::getOperationName(),
                                   adaptor.getInput(), resultType, *group,
                                   *reduction, false)
                       ->getResult(0);
    if (*reduction == "avg")
      result = divideAverage(rewriter, op.getLoc(), result, group->size());
    rewriter.replaceOp(op, result);
    return success();
  }
};

class ConvertReduceScatterTensor
    : public ConvertAtenOp<C10dFunctionalReduceScatterTensorOp> {
public:
  using ConvertAtenOp::ConvertAtenOp;

  LogicalResult
  matchAndRewrite(C10dFunctionalReduceScatterTensorOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto group = resolveGroup(op, op.getGroupName(), op.getGroupSize());
    if (failed(group))
      return failure();
    auto inputType = dyn_cast<RankedTensorType>(adaptor.getInput().getType());
    auto resultType = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getResult().getType()));
    if (failed(checkTensorTypes(op, inputType, resultType, true)) ||
        failed(checkSameDimensions(op, inputType, resultType, 1)))
      return failure();
    if (inputType.isDynamicDim(0) && !resultType.isDynamicDim(0))
      return op.emitError("cannot narrow a dynamic scatter dimension to a "
                          "static result dimension without a runtime check");
    if (!inputType.isDynamicDim(0)) {
      int64_t inputDim = inputType.getDimSize(0);
      if (inputDim % group->size() != 0)
        return op.emitError(
            "input leading dimension must be divisible by group_size");
      if (!resultType.isDynamicDim(0) &&
          resultType.getDimSize(0) != inputDim / group->size())
        return op.emitError("result leading dimension must equal input "
                            "dimension divided by group_size");
    }
    auto reduction =
        getReduction(op, op.getReduceOp(), inputType.getElementType());
    if (failed(reduction))
      return failure();
    Value result = createReduction(
                       rewriter, op.getLoc(),
                       stablehlo::ReduceScatterOp::getOperationName(),
                       adaptor.getInput(), resultType, *group, *reduction, true)
                       ->getResult(0);
    if (*reduction == "avg")
      result = divideAverage(rewriter, op.getLoc(), result, group->size());
    rewriter.replaceOp(op, result);
    return success();
  }
};

class ConvertAllToAllSingle
    : public ConvertAtenOp<C10dFunctionalAllToAllSingleOp> {
public:
  using ConvertAtenOp::ConvertAtenOp;

  LogicalResult
  matchAndRewrite(C10dFunctionalAllToAllSingleOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto group = resolveGroup(op, op.getGroupName());
    if (failed(group))
      return failure();
    auto inputType = dyn_cast<RankedTensorType>(adaptor.getInput().getType());
    auto resultType = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getResult().getType()));
    if (failed(checkTensorTypes(op, inputType, resultType, true)))
      return failure();
    // StableHLO all_to_all performs equal-sized exchanges. The functional
    // primitive allocates its output from sum(output_split_sizes); unlike the
    // higher-level wrapper's None arguments, empty primitive lists do not
    // reliably express equal splits. Require explicit per-peer counts proving
    // an equal-split operation, without specializing symbolic input sizes.
    auto checkSplits = [&](Value splitList) -> LogicalResult {
      SmallVector<Value> splits;
      if (!getListConstructElements(splitList, splits))
        return op.emitError(
            "all_to_all_single requires an explicit split list");
      if (splits.empty())
        return op.emitError("all_to_all_single requires non-empty explicit "
                            "split lists; the native primitive allocates the "
                            "output from their sum");
      if (static_cast<int64_t>(splits.size()) != group->size())
        return op.emitError(
            "split list length must equal the process-group size");
      int64_t first;
      if (matchPattern(splits.front(), m_TorchConstantInt(&first))) {
        if (first < 0 || !llvm::all_of(
                             splits,
                             [&](Value value) {
                               int64_t size;
                               return matchPattern(value,
                                                   m_TorchConstantInt(&size)) &&
                                      size == first;
                             }))
          return op.emitError(
              "all_to_all_single currently supports only equal split sizes");
        if (first > std::numeric_limits<int64_t>::max() / group->size())
          return op.emitError("all_to_all split size sum overflows int64");
        if (inputType.isDynamicDim(0))
          return op.emitError(
              "explicit constant split sizes require a known leading "
              "dimension; use symbolic equal splits for a dynamic leading "
              "dimension");
        if (inputType.getDimSize(0) != first * group->size())
          return op.emitError(
              "equal split sizes must sum to the input leading dimension");
        return success();
      }
      // torch.export represents runtime equal splits as repeated
      // input.size(0) // group_size. Recognize that relationship directly;
      // accepting arbitrary equal SSA values would discard their total-size
      // constraint and could silently exchange the wrong number of elements.
      for (Value split : splits) {
        auto divide = split.getDefiningOp<AtenFloordivIntOp>();
        int64_t divisor, dim;
        auto size = divide ? divide.getA().getDefiningOp<AtenSizeIntOp>()
                           : AtenSizeIntOp();
        if (!divide || !size || size.getSelf() != op.getInput() ||
            !matchPattern(divide.getB(), m_TorchConstantInt(&divisor)) ||
            divisor != group->size() ||
            !matchPattern(size.getDim(), m_TorchConstantInt(&dim)) ||
            (dim != 0 && dim != -inputType.getRank()))
          return op.emitError("symbolic split sizes must equal input.size(0) "
                              "divided by group size");
      }
      return success();
    };
    if (failed(checkSplits(op.getInputSplitSizes())) ||
        failed(checkSplits(op.getOutputSplitSizes())))
      return failure();
    if (failed(checkSameDimensions(op, inputType, resultType)))
      return failure();
    if (!inputType.isDynamicDim(0) &&
        inputType.getDimSize(0) % group->size() != 0)
      return op.emitError(
          "input leading dimension must be divisible by group size");
    OperationState state(op.getLoc(),
                         stablehlo::AllToAllOp::getOperationName());
    state.addOperands(adaptor.getInput());
    state.addTypes(resultType);
    state.addAttribute("split_dimension", rewriter.getI64IntegerAttr(0));
    state.addAttribute("concat_dimension", rewriter.getI64IntegerAttr(0));
    state.addAttribute("split_count",
                       rewriter.getI64IntegerAttr(group->size()));
    state.addAttribute("replica_groups", group->attribute(rewriter));
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }
};

class ConvertBroadcast : public ConvertAtenOp<C10dFunctionalBroadcastOp> {
public:
  using ConvertAtenOp::ConvertAtenOp;

  LogicalResult
  matchAndRewrite(C10dFunctionalBroadcastOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto group = resolveGroup(op, op.getGroupName());
    if (failed(group))
      return failure();
    auto inputType = dyn_cast<RankedTensorType>(adaptor.getInput().getType());
    auto resultType = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getResult().getType()));
    if (failed(checkTensorTypes(op, inputType, resultType)) ||
        failed(checkSameDimensions(op, inputType, resultType)))
      return failure();
    int64_t source;
    if (!matchPattern(op.getSrc(), m_TorchConstantInt(&source)) || source < 0 ||
        source >= group->size())
      return op.emitError(
          "broadcast requires a constant src rank in the resolved group");
    // collective_broadcast uses the first replica in each group as its root.
    // Put the requested global rank first without changing group membership.
    std::swap(group->ranks[0], group->ranks[source]);
    OperationState state(op.getLoc(),
                         stablehlo::CollectiveBroadcastOp::getOperationName());
    state.addOperands(adaptor.getInput());
    state.addTypes(resultType);
    state.addAttribute("replica_groups", group->attribute(rewriter));
    rewriter.replaceOp(op, rewriter.create(state)->getResults());
    return success();
  }
};

bool isSynchronousCollectiveValue(Value value) {
  Operation *producer = value.getDefiningOp();
  if (!producer)
    return false;
  if (isa<C10dFunctionalAllGatherIntoTensorOp, C10dFunctionalAllReduceOp,
          C10dFunctionalReduceScatterTensorOp, C10dFunctionalAllToAllSingleOp,
          C10dFunctionalBroadcastOp, stablehlo::AllGatherOp,
          stablehlo::AllReduceOp, stablehlo::ReduceScatterOp,
          stablehlo::AllToAllOp, stablehlo::CollectiveBroadcastOp>(producer))
    return true;
  // Average adds local scaling after a synchronous reduction. The reduction
  // has already completed before this ordinary tensor arithmetic executes.
  if (isa<stablehlo::DivOp>(producer))
    return isa_and_nonnull<stablehlo::AllReduceOp, stablehlo::ReduceScatterOp>(
        producer->getOperand(0).getDefiningOp());
  return false;
}

class ConvertWaitTensor : public ConvertAtenOp<C10dFunctionalWaitTensorOp> {
public:
  using ConvertAtenOp::ConvertAtenOp;

  LogicalResult
  matchAndRewrite(C10dFunctionalWaitTensorOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto function = op->getParentOfType<func::FuncOp>();
    bool readyInput = false;
    if (Attribute attribute =
            function->getAttr("torch.distributed_ready_inputs")) {
      auto indices = dyn_cast<DenseI64ArrayAttr>(attribute);
      if (!indices)
        return op.emitError("torch.distributed_ready_inputs must be an "
                            "array<i64> of entry argument indices");
      auto argument = dyn_cast<BlockArgument>(op.getTensor());
      bool isEntryArgument =
          argument && argument.getOwner() == &function.getBody().front();
      for (int64_t index : indices.asArrayRef()) {
        if (index < 0 || index >= function.getNumArguments())
          return op.emitError("torch.distributed_ready_inputs index is outside "
                              "the function argument range");
        readyInput |= isEntryArgument &&
                      index == static_cast<int64_t>(argument.getArgNumber());
      }
    }
    // Only the collective lowered in this file has a proven synchronous
    // implementation. Entry arguments additionally require an explicit caller
    // contract that the tensor has already completed any asynchronous work.
    // That contract never applies to an internal or unknown async producer.
    if (!isSynchronousCollectiveValue(op.getTensor()) &&
        !isSynchronousCollectiveValue(adaptor.getTensor()) && !readyInput)
      return op.emitError(
          "wait_tensor requires a directly produced "
          "supported synchronous collective or an entry argument "
          "listed in torch.distributed_ready_inputs");
    rewriter.replaceOp(op, adaptor.getTensor());
    return success();
  }
};

} // namespace

void mlir::torch::torch_to_stablehlo::populateCollectiveOpPatternsAndLegality(
    TypeConverter &typeConverter, RewritePatternSet &patterns,
    ConversionTarget &target, const TorchToStablehloOptions &options) {
  target.addIllegalOp<
      C10dFunctionalAllReduceOp, C10dFunctionalAllGatherIntoTensorOp,
      C10dFunctionalReduceScatterTensorOp, C10dFunctionalAllToAllSingleOp,
      C10dFunctionalBroadcastOp, C10dFunctionalWaitTensorOp>();
  patterns.add<ConvertAllReduce, ConvertAllGatherIntoTensor,
               ConvertReduceScatterTensor, ConvertAllToAllSingle,
               ConvertBroadcast, ConvertWaitTensor>(
      typeConverter, patterns.getContext(), options);
}
