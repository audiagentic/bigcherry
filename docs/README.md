# Documentation

BigCherry's documentation is organised by the part of the project it
describes.

| Location | Contents |
| --- | --- |
| [Reference](reference/README.md) | Engine architecture, dispatch, components, patch contracts, testing and build detail |
| [Radiance](reference/engines/radiance/README.md) | Primary engine: mixed-generation AMD kernels, remote experts and serving |
| [Planning](planning/) | Active technical designs, decisions and implementation status |
| [Evidence](evidence/) | Retained measurements and qualification results |
| [Releases](releases/) | Release notes and recorded changes |
| [Archive](archive/) | Superseded designs and historical findings |

The technical detail for each patch or component lives with its source,
under `engines/llamacpp/patches/`, `engines/radiance/patches/` or
`engines/radiance/components/`. The
[patch and component documentation format](reference/DOC_STRUCTURE.md)
defines the section headings used by the generated catalogues.

See [Radiance layouts and models](reference/engines/radiance/README.md#choose-a-layout)
for the current starting points. [llama.cpp](reference/engines/llamacpp/README.md)
is deprecated. Its build notes and patches remain available in the technical reference.
The [Radiance lab history](archive/radiance/LAB_HISTORY.md) is archived.

Transient traces and large run outputs are stored separately under
`artifacts/`; they are not part of the maintained reference.
