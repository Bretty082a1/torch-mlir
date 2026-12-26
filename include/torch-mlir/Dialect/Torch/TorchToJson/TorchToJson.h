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
#ifndef TORCHMLIR_DIALECT_TORCH_TORCHTOJSON_TORCHTOJSON_H
#define TORCHMLIR_DIALECT_TORCH_TORCHTOJSON_TORCHTOJSON_H

#include <fstream>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include "torch-mlir/Dialect/Torch/IR/TorchOps.h"
#include "llvm/Support/FileUtilities.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/ToolUtilities.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Types.h"

using json = nlohmann::json;

namespace mlir {
namespace torch {
namespace Torch {
constexpr auto kJsonKeyOpDesc = "op_desc";
constexpr auto kJsonKeyInputDesc = "input_desc";
constexpr auto kJsonKeyShape = "shape";
constexpr auto kJsonKeyDataType = "data_type";
constexpr auto kJsonKeyOutputDesc = "output_desc";
constexpr auto kJsonKeyName = "name";
constexpr auto kJsonKeyTensorName = "tensor_name";
constexpr auto kJsonKeyValue = "value";
constexpr auto kJsonKeyProcess = "process";
constexpr auto kJsonKeyOp = "op";
constexpr auto kJsonKeyIRType = "ir_type";
constexpr auto JsonKeyIRTypeDefault = "torch-mlir";
constexpr auto kJsonValueInt = "int";
constexpr auto kJsonValueFloat = "float";
constexpr auto kJsonValueBool = "bool";
constexpr auto kJsonValueString = "string";
constexpr auto kJsonValueUnknown = "unknown";
constexpr auto kJsonValueInput = "input";
constexpr auto kJsonValueOutput = "output";
constexpr auto kJsonKeyTargetInfo = "target_info";
constexpr auto kJsonKeyArch = "arch";
constexpr auto kJsonKeyFeature = "feature";
constexpr auto kJsonKeySystem = "system";

std::string mlirToJson(ModuleOp &moduleOp);
LogicalResult mlirToJsonOpt(int argc, char **argv, llvm::StringRef toolName, DialectRegistry &registry);
class JsonOpBuilder {
 public:
  JsonOpBuilder() = default;
  explicit JsonOpBuilder(Operation *newOp) : op(newOp) {}
  virtual ~JsonOpBuilder() = default;
  virtual json build();
  virtual json getInputsJson();
  virtual json getInputJson(const Value &opnd);
  virtual json getOutputsJson();
  virtual json getOutputJson(const Value &opnd);
  virtual std::string getOpName();
  virtual json getTensorJson(const Value &opnd);
  virtual json getValueJson(const Value &opnd);
  static std::string getDataType(const Type &type);
  virtual std::string dump(const Value &value);
  virtual void addProto(const std::string name, JsonOpBuilder *builder) { protoMap[name] = builder; }
  virtual std::shared_ptr<JsonOpBuilder> clone(Operation *newOp) { return std::make_shared<JsonOpBuilder>(newOp); }
  static std::shared_ptr<JsonOpBuilder> getProto(const std::string name, Operation *newOp) {
    if (protoMap.find(name) == protoMap.end()) {
      return std::make_shared<JsonOpBuilder>(newOp);
    }
    return protoMap[name]->clone(newOp);
  }

  json jsonListWrap(json js) const;
  json jsonListUnPack(json js) const;

 protected:
  Operation *op{nullptr};

 private:
  static std::unordered_map<std::string, JsonOpBuilder *> protoMap;
};

class JsonFuncBuilder : public JsonOpBuilder {
 public:
  JsonFuncBuilder() = default;
  explicit JsonFuncBuilder(Operation *op) : JsonOpBuilder(op) { (void)getFuncOp(); }
  virtual ~JsonFuncBuilder() = default;
  json build() override;
  std::string getOpName() override;
  json getOutputsJson() override;
  json getInputsJson() override;
  json getInnerOpsJson();
  func::FuncOp getFuncOp();
  std::shared_ptr<JsonOpBuilder> opBuilderFactory(Operation *op);

 private:
  SmallVector<Value, 4> inputs;
  SmallVector<Value, 4> outputs;
  func::FuncOp funcOp{nullptr};
  std::string process{"ascend"};
};

class UnknownOpBuilder : public JsonOpBuilder {
 public:
  explicit UnknownOpBuilder(Operation *op) : JsonOpBuilder(op) {}
  std::string getOpName() override;
  std::shared_ptr<JsonOpBuilder> clone(Operation *op) override { return std::make_shared<UnknownOpBuilder>(op); }

 private:
  static UnknownOpBuilder unKnownProto;
  UnknownOpBuilder() { addProto("unknown", &unKnownProto); }
};
}  // Torch
}  // torch
}  // namespace mlir

#endif // TORCHMLIR_DIALECT_TORCH_TORCHTOJSON_TORCHTOJSON_H