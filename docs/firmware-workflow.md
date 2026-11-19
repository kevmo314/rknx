# Rebuilding RKNX firmware

For the observed H1/P1 exports, the RKNN3 Toolkit generates per-core `rv32imfv_zicsr_zvfh` firmware. Generated
layer files such as `generate_model_task_0_layer_N.nrvsrc` contain sequences of `submit_<hash>_<n>()` calls
that program CNA, DPU, and DMA engine tasks. The generated build also links Rockchip's kernel and RCCL libraries.

Run the source capture and rebuild steps inside the toolkit container with the matching RKNRV toolchain.
Set `RKNRV_TOOLCHAIN_ROOT_PATH` to the toolchain root for decryption and compilation. The helper uses P1
LLM build settings by default. Match the original graph's settings when rebuilding a different graph.

1. Start capture before the model build. The toolkit removes its temporary compiler dumps when the build finishes.

   ```bash
   bash tools/nrv_src.sh capture build/nrvgen/model &
   # Run the model conversion in the same container.
   ```

2. Preprocess and decrypt the chosen shape and core with the same per-file flags from the generated Makefile.
   The helper uses the toolchain's own `-fdecrypt-source` option.

   ```bash
   bash tools/nrv_src.sh decrypt build/nrvgen/model 1 7
   ```

3. The plain sources appear in `build/nrvgen/model/plain/src/dyn_shape1/core_7/`. Rebuild them as-is for a byte
   comparison, or edit them and rebuild. The linked image is written under the corresponding `plain/build/` directory.

   ```bash
   bash tools/nrv_src.sh build build/nrvgen/model 1 7
   ```

4. Extract the original image for comparison. Give the replacement its core and shape filename, then patch into a
   fresh copy of the container. The patcher verifies the resulting layout and checks that the image fits its old slot.

   ```bash
   python3 tools/rknx_tool.py extract-fw model.rknn original-fw
   mkdir -p replacement-fw
   cp build/nrvgen/model/plain/build/dyn_shape1/core_7/generate_model.bin replacement-fw/shape1_core7.bin
   cmp original-fw/shape1_core7.bin replacement-fw/shape1_core7.bin
   python3 tools/rknx_tool.py patch-fw model.rknn model-patched.rknn replacement-fw
   ```

   Use `cmp` to verify an unmodified rebuild. After an intentional edit, validate the patched model on the matching target
   by comparing outputs against a run with the original model.

An unmodified decode image from a pruned 1.7B LLM rebuilt byte-for-byte for core 7 in the reference experiment
(1,132,800 bytes). The compiler's `enable_flash_attention` and `pipeline_fuse` options did not change the decode
image in that experiment.

[fw_tasks.py](../tools/fw_tasks.py) splits the observed layer firmware around task barriers,
[fw_emu.py](../tools/fw_emu.py) traces register writes and descriptor copies, and
[fw_patch.py](../tools/fw_patch.py) replaces instruction words after checking their expected original values.
