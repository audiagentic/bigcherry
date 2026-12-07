"""--allow-mixed-arch: a documented model option that lets the planner build a tensor-parallel group across GPU architectures."""
import re
from bigcherry.patcher import Edit, FilePatch

RATIONALE = ("Exact unique source shape (rad0016 and rad0098 output); a changed or duplicated anchor refuses. The option is "
             "off by default and keys on nothing: no model, architecture or card type.")


def edit(id_, anchor, text, tail=''):
    # A tail lookahead keeps an anchor that is a prefix of its own output from re-applying over a drifted copy of it.
    # The guard is the whole output, so a drifted copy of it refuses instead of reading as applied.
    return Edit(id=id_, anchor=re.escape(anchor) + tail, mode="replace", text=text, guard=re.escape(text),
                expect_matches=1, max_span_lines=4, rationale=RATIONALE)


FIELD_BEFORE = '    std::vector<std::string> rank_devices;\n'
FIELD_AFTER = (FIELD_BEFORE +
               '    /* --allow-mixed-arch (BigCherry rad0099): the planner may put the ranks of one engine on cards of different\n'
               '     * architectures when it chooses them itself (no models.NAME.cards, no --rank-devices). Off: one architecture. */\n'
               '    bool allow_mixed_arch = false;\n')

OPT_BEFORE = '                     return std::string(c.tp_wire_unvalidated ? "on (lab diagnosis)" : "off"); }),\n'
OPT_AFTER = (OPT_BEFORE +
             '        opt_flag("--allow-mixed-arch",\n'
             '                 "BigCherry rad0099: let the planner build a tensor-parallel group\\n"\n'
             '                 "across GPU architectures when the config names neither cards nor\\n"\n'
             '                 "--rank-devices; each rank loads its own architecture\'s code through\\n"\n'
             '                 "the explicit rank path. Off: one architecture, as upstream",\n'
             '                 &Config::allow_mixed_arch, true),\n')

PATCHES = (
    FilePatch(path='core/rad_core.h', language="none", description='Config::allow_mixed_arch', edits=(
        edit('mixed-arch-field', FIELD_BEFORE, FIELD_AFTER, r'(?!    /\* --allow-mixed-arch)'),
    )),
    FilePatch(path='core/config.cpp', language="none", description='--allow-mixed-arch option', edits=(
        edit('mixed-arch-option', OPT_BEFORE, OPT_AFTER, r'(?!        opt_flag\("--allow-mixed-arch")'),
    )),
    FilePatch(path='core/fleet/fleet.cpp', language="none", description='the planner honours --allow-mixed-arch', edits=(
        edit('mixed-arch-group',
             'if (e.cards.empty() && e.cfg.rank_devices.empty()) return group_by_arch(cards);',
             'if (e.cards.empty() && e.cfg.rank_devices.empty() && !e.cfg.allow_mixed_arch) return group_by_arch(cards);'),
        edit('mixed-arch-ranks',
             'if (cfg.rank_devices.empty() && !m.entry.cards.empty())',
             'if (cfg.rank_devices.empty() && (!m.entry.cards.empty() || cfg.allow_mixed_arch))'),
    )),
)
