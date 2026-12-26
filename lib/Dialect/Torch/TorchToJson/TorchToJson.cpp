/**
 * Copyright 2023 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "torch-mlir/Dialect/Torch/TorchToJson/TorchToJson.h"
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "torch-mlir/Dialect/Torch/IR/TorchTypes.h"
#include <nlohmann/json.hpp>
#include "llvm/Support/CommandLine.h"

using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::Torch;
namespace mlir::torch::Torch {

namespace {
std::string extractLastSubstr(const std::string &input) {
  return input;
}
} // namespace

struct NameFactory {
  int count{0};
  std::string prefix;
  explicit NameFactory(const std::string &newPrefix) : prefix(newPrefix) {}
  std::string get() { return prefix + "_" + std::to_string(count++); }
  void reset() { count = 0; }
};

func::FuncOp getCalledFunction(CallOpInterface callOp) {
  SymbolRefAttr sym = callOp.getCallableForCallee().dyn_cast<SymbolRefAttr>();
  if (!sym) return nullptr;
  return dyn_cast_or_null<func::FuncOp>(SymbolTable::lookupNearestSymbolFrom(callOp, sym));
}

struct NameManager {
  DenseMap<Value, std::string> nameMap;
  DenseMap<Value, Value> callArgsMap;
  NameFactory inputNameFactory{NameFactory(kJsonValueInput)};
  NameFactory outputNameFactory{NameFactory(kJsonValueOutput)};
  void set(Value value, const std::string &name) { nameMap[value] = name; }
  void setInput(const Value &value) {
    if (nameMap.find(value) == nameMap.end()) {
      set(value, inputNameFactory.get());
    }
  }

  void setOutput(const Value &value) {
    if (nameMap.find(value) == nameMap.end()) {
      set(value, outputNameFactory.get());
    }
  }

  std::string getInput(const Value &value) {
    if (callArgsMap.find(value) != callArgsMap.end()) {
      setInput(callArgsMap[value]);
      return nameMap[callArgsMap[value]];
    }
    setInput(value);
    return nameMap[value];
  }

  std::string getOutput(const Value &value) {
    if (callArgsMap.find(value) != callArgsMap.end()) {
      setOutput(callArgsMap[value]);
      return nameMap[callArgsMap[value]];
    }
    setOutput(value);
    return nameMap[value];
  }

  void bind(func::CallOp callOp) {
    auto realInputs = SmallVector<Value>(callOp->getOperands());
    auto realOutputs = SmallVector<Value>(callOp->getResults());
    auto func = getCalledFunction(callOp);
    size_t i = 0;
    for (Value opnd : func.getBody().front().getArguments()) {
      callArgsMap[opnd] = realInputs[i++];
    }
    i = 0;
    func.walk([&](func::ReturnOp op) {
      for (mlir::Value opnd : op.getOperation()->getOperands()) {
        callArgsMap[opnd] = realOutputs[i++];
      }
    });
  }

  void clear() {
    nameMap.clear();
    callArgsMap.clear();
    inputNameFactory.reset();
    outputNameFactory.reset();
  }
} nameManager;

std::unordered_map<std::string, JsonOpBuilder *> JsonOpBuilder::protoMap;

std::string JsonOpBuilder::dump(const Value &value) {
  std::string tmp;
  llvm::raw_string_ostream str(tmp);
  str << value;
  return str.str();
}

std::string JsonOpBuilder::getDataType(const Type &type) {
  if (isa<mlir::BFloat16Type>(type)) {
    return "bfloat16";
  }
  if (auto it = dyn_cast<mlir::IntegerType>(type)) {
    return (it.isUnsigned() ? "uint" : kJsonValueInt) + std::to_string(it.getWidth());
  }else if (auto it = dyn_cast<mlir::FloatType>(type)) {
    return kJsonValueFloat + std::to_string(it.getWidth());
  }else if (isa<Torch::FloatType>(type)) {
    return std::string(kJsonValueFloat) + "32";
  }else if (isa<Torch::IntType>(type)) {
    return std::string(kJsonValueInt) + "64";
  }else if (isa<Torch::BoolType>(type)) {
    return "bool";
  }else if (isa<Torch::StringType, Torch::DeviceType>(type)) {
    return "str";
  }else if (isa<Torch::NoneType>(type)) {
    return "none";
  }else if (auto listTy = dyn_cast<Torch::ListType>(type)) {
    Type elemTy = listTy.getContainedType();
    if (isa<IntType>(elemTy))
      return "list<int>";
    if (isa<FloatType>(elemTy))
      return "list<float>";
    if (isa<BoolType>(elemTy))
      return "list<bool>";
    if (isa<Torch::ValueTensorType>(elemTy) ||
        isa<Torch::NonValueTensorType>(elemTy))
        return "list<vtensor>";
    return "list<unknown>";
  }
  llvm::errs() << "unsupported data type for ";
  type.dump();
  return "unknown";
}

json JsonOpBuilder::getTensorJson(const Value &opnd) {
  json ret;
  Type type = opnd.getType();
  if (auto torchTensor = dyn_cast<BaseTensorType>(type)) {
    ret[kJsonKeyDataType] = getDataType(torchTensor.getDtype());
    std::vector<int64_t> shape;
    if (torchTensor.hasSizes()) {
      for (int64_t s : torchTensor.getSizes()) {
        shape.push_back(s == Torch::kUnknownSize ? -1 : s);
      }
    }
    ret[kJsonKeyShape] = shape;
    json valueJson = getValueJson(opnd);
    if (!valueJson.is_null()) {
      ret[kJsonKeyValue] = valueJson;
    }
  } else if (isa<Torch::IntType, Torch::FloatType, Torch::BoolType,
                 Torch::StringType, Torch::DeviceType, Torch::NoneType>(type)) {
    ret[kJsonKeyShape] = json::array();
    ret[kJsonKeyDataType] = getDataType(type);
    json valueJson = getValueJson(opnd);
    if (!valueJson.is_null()) {
      ret[kJsonKeyValue] = valueJson;
    }
  } else if (isa<Torch::ListType>(type)) { // other op
    ret[kJsonKeyDataType] = getDataType(type);
  } else {
    llvm::errs() << "unsupported op type for" << type << "\n";
    return "unknown";
  }
  return ret;
}

json JsonOpBuilder::getValueJson(const Value &opnd) {
  Operation *defOp = opnd.getDefiningOp();
  if (!defOp) return json();
  // Helper: JSON can't represent NaN/Inf as numbers reliably; encode as strings.
  auto floatToJson = [](double v) -> json {
    if (std::isnan(v))  return "nan";
    if (std::isinf(v))  return v > 0 ? "inf" : "-inf";
    return v;
  };
  if (auto strOp = dyn_cast<Torch::ConstantStrOp>(defOp)) {
    return strOp.getValue().str();
  }
  if (auto deviceOp = dyn_cast<Torch::ConstantDeviceOp>(defOp)) {
    return deviceOp.getValue().str();
  }
  if (auto intOp = dyn_cast<Torch::ConstantIntOp>(defOp)) {
    return static_cast<int64_t>(intOp.getValue());
  }
  if (auto floatOp = dyn_cast<Torch::ConstantFloatOp>(defOp)) {
    double v = floatOp.getValue().convertToDouble();
    return floatToJson(v);
  }
  if (auto boolOp = dyn_cast<Torch::ConstantBoolOp>(defOp)) {
    return boolOp.getValue();
  }
  if (isa<Torch::ConstantNoneOp>(defOp)) {
    return nullptr;
  }
  if (auto literalOp = dyn_cast<Torch::ValueTensorLiteralOp>(defOp)) {
    auto valueAttr = literalOp.getValue();

    if (auto denseAttr = dyn_cast<DenseElementsAttr>(valueAttr)) {
      auto elementToJson = [&](Attribute elem) -> json {
        if (auto value = dyn_cast<FloatAttr>(elem))
          return floatToJson(value.getValueAsDouble());
        if (auto value = dyn_cast<BoolAttr>(elem))
          return value.getValue();
        if (auto value = dyn_cast<IntegerAttr>(elem)) {
          // IntegerAttr::getInt() only accepts signless integers and indices.
          if (value.getType().isUnsignedInteger())
            return value.getUInt();
          return value.getValue().getSExtValue();
        }
        return nullptr;
      };
      if (denseAttr.isSplat())
        return elementToJson(denseAttr.getSplatValue<Attribute>());
      json arr = json::array();
      for (Attribute elem : denseAttr.getValues<Attribute>())
        arr.push_back(elementToJson(elem));
      return arr;
    }
    llvm::errs() << "Unsupported literal attr in ValueTensorLiteralOp\n";
    return json();
  }

  return json();
}

json JsonOpBuilder::jsonListWrap(json js) const {
  json ret = json::array();
  ret.push_back(js);
  return ret;
}

json JsonOpBuilder::jsonListUnPack(json js) const {
  if (js.is_array() && js.size() == 1) {
    return js[0];
  }
  return js;
}

json JsonOpBuilder::getInputJson(const Value &opnd) {
  json ret = getTensorJson(opnd);
  ret[kJsonKeyTensorName] = nameManager.getInput(opnd);
  return ret;
}

json JsonOpBuilder::getOutputJson(const Value &opnd) {
  json ret = getTensorJson(opnd);
  ret[kJsonKeyTensorName] = nameManager.getOutput(opnd);
  return ret;
}

json JsonOpBuilder::getInputsJson() {
  NameFactory nameFactory(kJsonValueInput);
  auto inputs = SmallVector<Value>(op->getOperands());
  json ret = json::array();
  for (Value &input : inputs) {
    json inputJson = getInputJson(input);
    ret.push_back(jsonListWrap(inputJson));
  }
  return ret;
}

json JsonOpBuilder::getOutputsJson() {
  NameFactory nameFactory(kJsonValueOutput);
  auto outputs = SmallVector<Value>(op->getResults());
  json ret = json::array();
  for (Value output : outputs) {
    json outputJson = getOutputJson(output);
    ret.push_back(outputJson);
  }
  return ret;
}

std::string JsonOpBuilder::getOpName() {
  // The benchmark JSON represents device literals as string constants.
  if (isa<Torch::ConstantDeviceOp>(op))
    return "Torch.constant.str";

  auto toCamelCase = [](const std::string &input) {
    std::string result;
    bool capitalize = false;
    for (char c : input) {
      if (c == '_') {
        capitalize = true;
      } else {
        if (capitalize) {
          result.push_back(std::toupper(c));
          capitalize = false;
        } else {
          result.push_back(
              result.empty() ? std::toupper(c) : std::tolower(c));
        }
      }
    }
    return result;
  };
  std::string torchOpName = op->getName().getStringRef().str();
  return toCamelCase(extractLastSubstr(torchOpName));
}

json JsonOpBuilder::build() {
  json ret;
  ret[kJsonKeyInputDesc] = getInputsJson();
  ret[kJsonKeyOutputDesc] = getOutputsJson();
  ret[kJsonKeyName] = getOpName();
  return ret;
}

func::FuncOp JsonFuncBuilder::getFuncOp() {
  if (funcOp == nullptr) {
    assert(isa<func::FuncOp>(op));
    funcOp = cast<func::FuncOp>(op);
  }
  return funcOp;
}

std::shared_ptr<JsonOpBuilder> JsonFuncBuilder::opBuilderFactory(Operation *op) {
  std::string OpName = extractLastSubstr(op->getName().getStringRef().str());
  return JsonOpBuilder::getProto(OpName, op);
}

json JsonFuncBuilder::getInnerOpsJson() {
  auto func = getFuncOp();
  Block &entryBlock = func.getBody().front();
  json ret = json::array();
  for (auto &opref : entryBlock.getOperations()) {
    auto op = &opref;
    if (isa<mlir::func::ReturnOp>(op)) {
      continue;
    }
    auto opbuilder = opBuilderFactory(op);
    ret.push_back(opbuilder->build());
  }
  return ret;
}

json JsonFuncBuilder::getInputsJson() {
  auto func = getFuncOp();
  json ret = json::array();
  Block &entryBlock = func.getBody().front();
  for (Value opnd : entryBlock.getArguments()) {
    ret.push_back(jsonListWrap(getInputJson(opnd)));
  }
  return ret;
}

json JsonFuncBuilder::getOutputsJson() {
  auto func = getFuncOp();
  json ret = json::array();
  func.walk([&](func::ReturnOp op) {
    for (mlir::Value opnd : op.getOperation()->getOperands()) {
      ret.push_back(getOutputJson(opnd));
    }
  });
  return ret;
}

std::string JsonFuncBuilder::getOpName() {
  auto func = getFuncOp();
  return func.getSymNameAttr().str();
}

json JsonFuncBuilder::build() {
  auto opname = getOpName();
  json json;
  json[kJsonKeyOp] = opname;
  json[kJsonKeyIRType] = JsonKeyIRTypeDefault;
  json[kJsonKeyProcess] = process;
  json[kJsonKeyInputDesc] = getInputsJson();
  json[kJsonKeyOpDesc] = getInnerOpsJson();
  json[kJsonKeyOutputDesc] = getOutputsJson();
  json[kJsonKeyTargetInfo] = {
      {kJsonKeyArch, "Ascend910B1"},
      {kJsonKeyFeature, "neon"},
      {kJsonKeySystem, "linux"},
  };
  return json;
}

func::FuncOp getMainFunc(ModuleOp &moduleOp) {
  Region &moduleRegion = moduleOp.getBodyRegion();
  if (moduleRegion.empty()) {
    return nullptr;
  }
  Block &moduleBlock = moduleRegion.front();
  if (moduleBlock.empty()) {
    return nullptr;
  }
  auto funcRanges = moduleBlock.getOps<func::FuncOp>();
  auto funcOps =
      std::vector<func::FuncOp>(funcRanges.begin(), funcRanges.end());
  if (funcOps.size() > 1) {
    return funcOps.back();
  }
  return nullptr;
}

SmallVector<func::FuncOp> getFuncsFromModule(ModuleOp &moduleOp) {
  Region &moduleRegion = moduleOp.getBodyRegion();
  if (moduleRegion.empty()) {
    return SmallVector<func::FuncOp>();
  }
  Block &moduleBlock = moduleRegion.front();
  if (moduleBlock.empty()) {
    return SmallVector<func::FuncOp>();
  }
  return SmallVector<func::FuncOp>(moduleBlock.getOps<func::FuncOp>());
}

std::string singleFuncToJson(func::FuncOp &funcOp) {
  nameManager.clear();
  return JsonFuncBuilder(funcOp).build().dump();
}

std::string singleFuncToJson(ModuleOp &moduleOp) {
  nameManager.clear();
  auto funcList = getFuncsFromModule(moduleOp);
  if (funcList.empty()) {
    llvm::errs() << "No func op found.\n";
    return "";
  } else if (funcList.size() != 1) {
    llvm::errs() << "Multiple op funcs must be invoked in main func.\n";
    return "";
  } else {
    return singleFuncToJson(funcList[0]);
  }
}

std::string mlirToJson(ModuleOp &moduleOp) {
  func::FuncOp mainFunc = getMainFunc(moduleOp);
  if (!mainFunc) {
    return singleFuncToJson(moduleOp);
  }
  return "not supported moduleop";
}

struct Options {
  llvm::cl::opt<std::string> inputMlirFile{"mlir-to-json", llvm::cl::Positional,
  llvm::cl::desc("the input kernel json file"), llvm::cl::init("")};

  llvm::cl::opt<std::string> outputFile{"o", llvm::cl::Positional, llvm::cl::desc("the output .json file"),
  llvm::cl::init("")};
};

LogicalResult mlirToJsonOpt(int argc, char **argv, llvm::StringRef toolName, DialectRegistry &registry) {
    Options options;
    (void)llvm::cl::ParseCommandLineOptions(argc, argv, toolName);
    if (options.inputMlirFile.empty()) {
        llvm::errs() << "Empty input mlir file, use -mlir-to-json option to "
        "indicate input mlir.\n";
        return LogicalResult::failure();
    }
    MLIRContext context(registry);
    auto moduleRef = parseSourceFile<ModuleOp>(options.inputMlirFile.data(), &context);
    if (!moduleRef) {
        llvm::errs() << "Parse input mlir file failed: " << options.inputMlirFile.data() << "\n";
        return LogicalResult::failure();
    }
    ModuleOp moduleOp = *moduleRef;
    auto res = mlirToJson(moduleOp);
    if (res.empty()) {
        llvm::errs() << "Convert mlir to json failed.\n";
        return LogicalResult::failure();
    }
    std::string inputFilename = std::string(options.inputMlirFile.data());
    std::string outputFilename = inputFilename.substr(0, inputFilename.find_last_of(".")) + ".json";
    if (!options.outputFile.empty()) {
        outputFilename = options.outputFile.data();
    }
    std::error_code EC;
    llvm::raw_fd_ostream outFile(outputFilename, EC, llvm::sys::fs::OF_Text);
    if (EC) {
        llvm::errs() << "Write json file to " << outputFilename << " failed: " << EC.message() << "\n";
        return LogicalResult::failure();
    }
    outFile << res;
    outFile.close();

    llvm::outs() << "Convert " << inputFilename << " to " << outputFilename << " successfully.\n";
    return LogicalResult::success();
}

} // namespace mlir
