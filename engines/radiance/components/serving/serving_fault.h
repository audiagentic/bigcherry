#pragma once
// RUM31: which child brought a serving session down. Children stop because of each other, so the first one reaped need
// not be the cause.
#include <string>
#include <sys/wait.h>
#include <vector>

namespace bc::serving::session {

struct ChildExit {
    std::string role;   // "engine" or "helperN"
    int status;         // as waitpid gave it
};

/* The index in `exits` (not empty, in the order seen) of the child to blame. `named_helper` is the helper the mailbox's
 * helper_fault names, -1 for none. In order: a helper ended by a signal, the named helper, a helper with a non-zero exit,
 * the engine, the first one seen. So an engine fault with helpers that follow it and exit 0 names the engine. */
inline size_t exit_cause(const std::vector<ChildExit>& exits, int named_helper) {
    const auto first = [&](auto&& is) {
        size_t i = 0;
        while (i < exits.size() && !is(exits[i])) ++i;
        return i;
    };
    const auto helper = [](const ChildExit& e) { return e.role.rfind("helper", 0) == 0; };
    size_t at = first([&](const ChildExit& e) { return helper(e) && WIFSIGNALED(e.status); });
    if (at == exits.size() && named_helper >= 0)
        at = first([&](const ChildExit& e) { return e.role == "helper" + std::to_string(named_helper); });
    if (at == exits.size())
        at = first([&](const ChildExit& e) { return helper(e) && WIFEXITED(e.status) && WEXITSTATUS(e.status) != 0; });
    if (at == exits.size()) at = first([](const ChildExit& e) { return e.role == "engine"; });
    return at == exits.size() ? 0 : at;
}

/* For a client of the front, which may be on a network: no PID and no log path. */
inline std::string exit_text(const ChildExit& e) {
    const std::string who = e.role == "engine" ? "the engine"
                            : e.role.rfind("helper", 0) == 0 ? "helper " + e.role.substr(6)
                                                             : e.role;
    if (WIFSIGNALED(e.status)) return who + " was killed (signal " + std::to_string(WTERMSIG(e.status)) + ")";
    if (WIFEXITED(e.status)) return who + " exited (exit " + std::to_string(WEXITSTATUS(e.status)) + ")";
    return who + " is gone";
}

} // namespace bc::serving::session
