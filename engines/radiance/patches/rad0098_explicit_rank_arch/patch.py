"""A model that names its ranks (--rank-devices, rad0016) is exempt from the fleet's one-architecture tensor-parallel rule."""
import re
from bigcherry.patcher import Edit, FilePatch

RATIONALE = ("Exact unique pinned source shape; a changed or duplicated anchor refuses. The explicit rank list is the "
             "operator's decision and rad0016 admits the world; only radiance's own device choice keeps the rule.")

OVERLOAD = (
    '    /* BigCherry rad0098: a model whose own config names its cards (models.NAME.cards, used in the listed order) or its\n'
    '     * ranks (--rank-devices, admitted by rad0016) has chosen them, mixed architectures included: they are one group.\n'
    '     * Only when it names neither, and the planner must choose, does the one-architecture partition apply. */\n'
    '    std::vector<std::vector<int>> group_by_arch(const std::vector<int>& cards, const ModelEntry& e) const {\n'
    '        if (e.cards.empty() && e.cfg.rank_devices.empty()) return group_by_arch(cards);\n'
    '        std::vector<std::vector<int>> groups;\n'
    '        if (!cards.empty()) groups.push_back(cards);\n'
    '        return groups;\n'
    '    }\n')

BASE_TAIL = ('        for (const std::string& a : order) groups.push_back(std::move(by[a]));\n'
             '        return groups;\n'
             '    }\n')


def edit(id_, anchor, text, guard=None, tail=''):
    # The guard is the whole output, so a drifted copy of it refuses instead of reading as applied.
    guard = text if guard is None else guard
    return Edit(id=id_, anchor=re.escape(anchor) + tail, mode="replace", text=text, guard=re.escape(guard),
                expect_matches=1, max_span_lines=4, rationale=RATIONALE)


PATCHES = (
    FilePatch(path='core/fleet/fleet.cpp', language="none",
              description='Explicit rank devices are exempt from the one-architecture TP groups', edits=(
        # A drifted copy of the overload after the base function must refuse, not get a second overload beside it.
        edit('rank-arch-overload', BASE_TAIL, BASE_TAIL + OVERLOAD, tail=r'(?!    /\* BigCherry rad0098)'),
        edit('rank-arch-choose',
             'std::vector<std::vector<int>> groups = group_by_arch(may);',
             'std::vector<std::vector<int>> groups = group_by_arch(may, m.entry);'),
        edit('rank-arch-restore',
             'for (const auto& grp : group_by_arch(cards_of(m)))\n        if (grp.size() >= m.cards.size()) eligible',
             'for (const auto& grp : group_by_arch(cards_of(m), m.entry))\n        if (grp.size() >= m.cards.size()) eligible'),
        edit('rank-arch-room',
             'for (const std::vector<int>& grp : group_by_arch(cards_of(m))) {\n        std::vector<CardRoom> open;',
             'for (const std::vector<int>& grp : group_by_arch(cards_of(m), m.entry)) {\n        std::vector<CardRoom> open;'),
        edit('rank-arch-reload',
             '            for (const auto& grp : group_by_arch(avail))\n                max_same_arch',
             '            for (const auto& grp : group_by_arch(avail, e))\n                max_same_arch'),
        edit('rank-arch-startup',
             '        for (const auto& grp : group_by_arch(avail))\n            max_same_arch',
             '        for (const auto& grp : group_by_arch(avail, e))\n            max_same_arch'),
        edit('rank-arch-devices',
             '    cfg.devices = chosen;\n    cfg.report_once = m.loads > 0;',
             '    cfg.devices = chosen;\n'
             '    /* BigCherry rad0098: cards of different architectures take the explicit rank path (rad0016), which loads each\n'
             '     * rank\'s own code; the engine\'s own device choice stays one architecture. */\n'
             '    if (cfg.rank_devices.empty() && !m.entry.cards.empty())\n'
             '        for (int c : chosen)\n'
             '            if (arch_of(c) != arch_of(chosen.front())) {\n'
             '                for (int d : chosen) cfg.rank_devices.push_back(dev_pci_address(d));\n'
             '                break;\n'
             '            }\n'
             '    cfg.report_once = m.loads > 0;'),
    )),
)
