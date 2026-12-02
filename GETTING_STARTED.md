# Get started with BigCherry

Start with Radiance. BigCherry packages it with AMD kernel libraries, remote
expert workers and serving tools for supported model and GPU layouts.

## Use a release

Open [GitHub Releases](https://github.com/audiagentic/bigcherry/releases)
and look for a `bc-radiance` release. The
[install instructions](docs/reference/engines/radiance/RUNBOOK.md#install-a-verified-release)
show how to verify and install the runtime. Check the
[configuration examples](engines/radiance/configs/README.md) for model,
memory and GPU requirements before choosing a layout. After installation,
`bc-serve init` can suggest a config for your cards and print the launch
command. See [configuration setup](docs/reference/engines/radiance/RUNBOOK.md#a-config-for-a-new-host).

## Build from source

From the repository root, build the standard Linux Radiance lane:

```bash
PYTHONPATH=tools python -m bigcherry build --lane radiance:stock:linux-radiance
```

The lane builds the pinned engine, kernel libraries and BigCherry components
into a runtime bundle. See the [Radiance runbook](docs/reference/engines/radiance/RUNBOOK.md)
for prerequisites and other build lanes.

## Next steps

- [Radiance overview](docs/reference/engines/radiance/README.md):
  how the extensions fit together and what has been measured.
- [Patch and component catalogue](docs/reference/engines/radiance/ENHANCEMENTS.md):
  what each package does and its validation status.
- [Testing reference](docs/reference/testing/README.md):
  how to check a build or qualify a change.
