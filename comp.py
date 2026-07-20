import os
from os.path import join
import argparse
import shutil
import torch
import json

from qonnx.core.datatype import DataType
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.util.config import extract_model_config_to_json
from qonnx.util.cleanup import cleanup_model
from qonnx.transformation.merge_onnx_models import MergeONNXModels
from brevitas.export import export_qonnx
from finn.util.pytorch import ToTensor
from finn.transformation.qonnx.convert_qonnx_to_finn import ConvertQONNXtoFINN

from qonnx.transformation.lower_convs_to_matmul import LowerConvsToMatMul
from qonnx.transformation.general import (
    GiveReadableTensorNames,
    GiveUniqueNodeNames,
    #ApplyConfig,
)
from finn.transformation.general import ApplyConfig
from qonnx.transformation.infer_data_layouts import InferDataLayouts
from qonnx.transformation.infer_datatypes import InferDataTypes
from finn.transformation.streamline import Streamline
import finn.transformation.streamline.absorb as absorb
import finn.transformation.streamline.reorder as reorder

from qonnx.transformation.infer_shapes import InferShapes
import finn.transformation.fpgadataflow.convert_to_hw_layers as to_hw
from finn.transformation.fpgadataflow.insert_dwc import InsertDWC

import finn.builder.build_dataflow as build
import finn.builder.build_dataflow_config as build_cfg
from finn.util.basic import pynq_part_map

def step_yolov8_tidy_up(model: ModelWrapper, cfg: build_cfg.DataflowBuildConfig):
    model = model.transform(ConvertQONNXtoFINN())
    global_inp_name = model.graph.input[0].name
    ishape = model.get_tensor_shape(global_inp_name)
    chkpt_preproc_name = join(cfg.output_dir, "preproc.onnx")
    export_qonnx(ToTensor(), torch.randn(ishape), chkpt_preproc_name)
    pre_model = ModelWrapper(chkpt_preproc_name)
    pre_model = cleanup_model(pre_model)
    pre_model = pre_model.transform(ConvertQONNXtoFINN())
    model = model.transform(MergeONNXModels(pre_model))
    model.set_tensor_datatype(global_inp_name, DataType["UINT8"])
    return model

def step_yolov8_streamline(model: ModelWrapper):
    # Streamline
    model = model.transform(Streamline())
    model = model.transform(reorder.MoveAddPastJoinConcat())
    additional_streamline_transformations = [
# Reordena e simplifica as op afim
        reorder.MoveScalarLinearPastSplit(),
        reorder.MoveLinearPastFork(),
        reorder.MoveMulPastJoinAdd(),
        reorder.MoveMulPastJoinConcat(),
        Streamline(),
        reorder.MoveLinearPastFork(),
        reorder.MoveMulPastMaxPool(),
        reorder.MoveLinearPastFork(),
        reorder.MoveMulPastMaxPool(),
        reorder.MoveMulPastJoinConcat(),
        Streamline(),
        # Transposes
        LowerConvsToMatMul(),
        absorb.AbsorbTransposeIntoMultiThreshold(),
        absorb.AbsorbConsecutiveTransposes(),
        reorder.MakeScaleResizeNHWC(),
        reorder.MoveTransposePastSplit(),
        reorder.MoveTransposePastFork(),
        reorder.MoveTransposePastJoinAdd(),
        reorder.MoveTransposePastJoinConcat(),
        absorb.AbsorbConsecutiveTransposes(),
        reorder.MakeMaxPoolNHWC(),
        reorder.MoveTransposePastJoinConcat(),
        absorb.AbsorbConsecutiveTransposes()
        # Para os casos de redes binárias
        ConvertBipolarMatMulToXnorPopcount(),
    ]
    for trn in additional_streamline_transformations:
        model = model.transform(trn)
        model = model.transform(GiveUniqueNodeNames())
        model = model.transform(GiveReadableTensorNames())
        model = model.transform(InferDataTypes())
        model = model.transform(InferDataLayouts())
    return model

def step_yolov8_convert_to_hw_layers(model: ModelWrapper, cfg: build_cfg.DataflowBuildConfig):
    if cfg.standalone_thresholds:
        model = model.transform(to_hw.InferThresholdingLayer())
    model = model.transform(to_hw.InferQuantizedMatrixVectorActivation())
    model = model.transform(to_hw.InferPool())
    model = model.transform(to_hw.InferConvInpGen())
    model = model.transform(to_hw.InferAddStreamsLayer())
    model = model.transform(to_hw.InferConcatLayer())
    model = model.transform(to_hw.InferSplitLayer())
    model = model.transform(to_hw.InferUpsample())
    model = model.transform(to_hw.InferDuplicateStreamsLayer()) 

    model = model.transform(to_hw.InferBinaryMatrixVectorActivation()) # Para os casos de 1 bit 
    
    model = model.transform(InferShapes())
    model = model.transform(InferDataTypes())
    model = model.transform(InferDataLayouts())
    model = model.transform(GiveUniqueNodeNames())
    model = model.transform(GiveReadableTensorNames())
    return model


BUILD_DIR = os.environ["FINN_BUILD_DIR"]
BOARD = "KV260_SOM"
fpga_part = pynq_part_map[BOARD]
model_file = "2w2a.onnx"
folding_config_file = None 
specialize_layers_config_file = None 

OUTPUT_DIR = "KV260_SOM"

build_steps = [
    step_yolov8_tidy_up,
    step_yolov8_streamline,
    step_yolov8_convert_to_hw_layers,
    "step_create_dataflow_partition",
    "step_specialize_layers",
    "step_target_fps_parallelization",
    "step_apply_folding_config",
    "step_minimize_bit_width",
    "step_generate_estimate_reports",
    "step_hw_codegen",
    "step_hw_ipgen",
    "step_set_fifo_depths",
    "step_create_stitched_ip",
    "step_measure_rtlsim_performance",
    "step_out_of_context_synthesis",
    "step_synthesize_bitfile",
    "step_make_pynq_driver",
    "step_deployment_package",
]

with open("template_specialize_layers_notrash.json", 'r') as json_file:
    specialize_layers_config = json.load(json_file)

for key in specialize_layers_config:
    if "preferred_impl_style" in specialize_layers_config[key]:
        if key.startswith("MVAU"):
            specialize_layers_config[key]["preferred_impl_style"] = "hls"

with open("specialized.json", "w") as jsonFile:
    json.dump(specialize_layers_config, jsonFile)

cfg = build.DataflowBuildConfig(
    output_dir = OUTPUT_DIR,
    verbose = True,
    mvau_wwidth_max = 24,
    target_fps = 7,
    synth_clk_period_ns = 10.0,
    standalone_thresholds = False,
    fpga_part           = pynq_part_map[BOARD],
    folding_config_file = "folding_notrash_7fps.json",
    specialize_layers_config_file="specialized.json",
    steps               = build_steps,
    shell_flow_type     = build_cfg.ShellFlowType.VIVADO_ZYNQ,
    auto_fifo_strategy  = build_cfg.AutoFIFOSizingMethod.CHARACTERIZE,
    auto_fifo_depths = True,
    split_large_fifos   = True,
    generate_outputs=[
        build_cfg.DataflowOutputType.ESTIMATE_REPORTS,
        build_cfg.DataflowOutputType.STITCHED_IP,
        build_cfg.DataflowOutputType.RTLSIM_PERFORMANCE,
        build_cfg.DataflowOutputType.OOC_SYNTH,
        build_cfg.DataflowOutputType.BITFILE,
    ]
)
build.build_dataflow_cfg(model_file, cfg)
