# RKNX container layout

RKNX models can have the `.rknn` extension. The parser identifies the container by its leading `RKNX` bytes.
All numeric fields in the outer table below are little-endian. These offsets and relationships were observed in
the sample models used to build the [parser](../tools/rknx_tool.py).

| Byte offset | Structure | Fields |
|---|---|---|
| `0x00 .. 0x50` | Outer header | `RKNX\0\0\0\0` signature at `0x00`. Three `u64` values from `0x38` give `header_fb_size`, `cmd_base`, and `host_header_size`. |
| `0x50 .. sub_hdr_off` | `Header` FlatBuffer followed by `HostHeader` | The first FlatBuffer carries model metadata, including compiler and toolkit versions. `sub_hdr_off = 0x50 + header_fb_size + host_header_size`. |
| `sub_hdr_off .. sub_hdr_off + 0x58` | Submodel header | `RKNX_SUB` signature at offset zero. Three `u64` values from offset `0x08` give `sub_fb_size`, `command_size`, and `sub_pad`. |
| `sub_hdr_off + 0x58 .. cmd_base` | `SubModel` FlatBuffer followed by padding | The command area starts at `sub_hdr_off + 0x58 + sub_fb_size + sub_pad`. |
| `cmd_base .. EOF` | Firmware command area | `cmd_base + command_size` equals the file length. |

## Firmware command area

`ComputeGraphsLength()` gives the shape count. `NpuNumberPerVrv()` gives the core count.
For the observed layout, each core and shape pair has one `NNRV` v2 image. The image starts with a four-byte
`NNRV` signature, a `u32` version, and a `u32` text offset relative to the image start.

Images appear in core order, then shape order within each core. The parser identifies each core base from its
shape-zero image and verifies each image location against
`ComputeGraphs[shape].Tasks[core].Commands[0].Offset()`, which is relative to that core base.
`Commands[0].Size()` describes the allocated slot. Images in the observed layout are 512-byte aligned, and a
core region can contain trailing data outside its image slots. Summing slot sizes alone can give the wrong
core base.

`ComputeGraphs[0].MemoryAllocations[core]` supplies per-core weight, internal memory, KV cache, and total DDR
sizes. The parser also reports the corresponding model-level sizes from `SubModel`.

## Inspect a model

Use the Python environment for the RKNN3 Toolkit. The parser uses the toolkit's `rknn.fbs` bindings.
For instruction analysis, set `RKNRV_TOOLCHAIN_ROOT_PATH` to the Rockchip compiler installation or put
`llvm-objcopy` and `llvm-objdump` with RV32 vector support on `PATH`.

```bash
python3 tools/rknx_tool.py inspect model.rknn --json report.json
python3 tools/rknx_tool.py extract-fw model.rknn firmware
```

Extraction produces one binary per core and shape and a manifest. The firmware tools assume the observed H1/P1
and NNRV v2 layouts. Validate other targets and toolkit versions against representative models.
