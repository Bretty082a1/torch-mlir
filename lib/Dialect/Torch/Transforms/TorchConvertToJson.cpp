//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Also available under a BSD-style license. See LICENSE.
//
//===----------------------------------------------------------------------===//

#include <experimental/filesystem>
#include <iostream>
#include "mlir/Pass/Pass.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/IR/Builders.h"
#include "torch-mlir/Dialect/Torch/TorchToJson/TorchToJson.h"

using namespace mlir;
using namespace mlir::torch;
using namespace mlir::torch::Torch;
namespace mlir::torch::Torch {

#define GEN_PASS_DECL_TORCHTOJSON
#define GEN_PASS_DEF_TORCHTOJSON
#include "torch-mlir/Dialect/Torch/Transforms/Passes.h.inc"

namespace {

bool dumpMainFuncJson(ModuleOp moduleOp,
                      const std::string &funcName,
                      llvm::StringRef outputName) {
  auto jsonStr = mlirToJson(moduleOp);
  if (jsonStr.empty()) {
    llvm::errs() << "Convert mlir to json failed.\n";
    return false;
  }
  llvm::SmallString<256> filePath;
  if (!outputName.empty()) {
    filePath = outputName;
  } else {
    filePath = funcName + "_.info";
  }
  llvm::SmallString<256> parentPath =
      llvm::sys::path::parent_path(filePath);
  if (!parentPath.empty()) {
    if (std::error_code EC = llvm::sys::fs::create_directories(parentPath)) {
      llvm::errs() << "Create output directory " << parentPath
                   << " failed: " << EC.message() << "\n";
      return false;
    }
  }
  std::error_code EC;
  llvm::raw_fd_ostream outFile(filePath, EC, llvm::sys::fs::OF_Text);
  if (EC) {
    llvm::errs() << "Write info file to " << filePath
                 << " failed: " << EC.message() << "\n";
    return false;
  }
  outFile << jsonStr;
  return true;
}

} // namespace

namespace {
class TorchToJsonPass
    : public impl::TorchToJsonBase<TorchToJsonPass> {
  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (!dumpMainFuncJson(funcOp->getParentOfType<ModuleOp>(),
                          funcOp.getSymName().str(),
                          outputName)) {
      llvm::errs() << "Dump main func json failed.\n";
      signalPassFailure();
      return;
    }
  }
};
} // namespace

std::unique_ptr<OperationPass<func::FuncOp>>
createTorchToJsonPass() {
  return std::make_unique<TorchToJsonPass>();
}

} // namespace mlir::torch::Torch