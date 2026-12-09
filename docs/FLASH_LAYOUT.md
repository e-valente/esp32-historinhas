# Flash layout

Historinhas uses the full 16 MiB flash available on the ESP32-S3 N16R8.
`firmware/historinhas/partitions.csv` is the single source of truth for both
deployment paths.

![Flash layout and deployment flow](diagrams/flash-layout.svg)

The editable source is [flash-layout.drawio](diagrams/flash-layout.drawio).

| Partition | Offset | Size | Purpose |
| --- | ---: | ---: | --- |
| `factory` | `0x010000` | `0x180000` | Firmware application |
| `model` | `0x190000` | `0xE60000` | Memory-mapped model binary |

The deployment script obtains the model offset and capacity from the partition
CSV instead of duplicating them. It refuses an artifact larger than the `model`
partition before flashing.

The sole selected image is
`artifacts/versions/v1-distilled-int4-lsq4k/model.bin`: **15,036,876 bytes** in a
**15,073,280-byte** partition, leaving **36,404 bytes**. Serialized flash capacity
does not establish physical boot or runtime memory fit. The `nvs` region starts
at `0x9000` (size `0x5000`); `coredump` starts at `0xFF0000` (size `0x10000`).
Preserve the complete partition CSV.

```bash
python3 firmware/historinhas/tools/partition_layout.py --name model
stat -c '%n: %s bytes' artifacts/versions/v1-distilled-int4-lsq4k/model.bin
```

The model is not embedded in the firmware image. Use the complete
[deployment workflow](FLASHING.md) to write both partitions; bare firmware upload
does not install the model. `scripts/deploy_pio.sh --build-only` compiles without
writing either partition or requiring a board.
