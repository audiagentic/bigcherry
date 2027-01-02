#pragma once
// RUM31: what brought a serving session down. The helpers run inside the engine, so the engine is the process that ends;
// the mailbox says whether a helper was the cause.
#include <optional>
#include <string>
#include <sys/wait.h>

namespace bc::serving::session {

/* A helper that refused a request and is still running: the engine traps on its status. */
struct Refused {
    unsigned helper;
    int status;
};

/* For a client of the front, which may be on a network: no PID and no log path. `status` is as waitpid gave it. */
inline std::string exit_text(int status) {
    if (WIFSIGNALED(status)) return "the engine was killed (signal " + std::to_string(WTERMSIG(status)) + ")";
    if (WIFEXITED(status)) return "the engine exited (exit " + std::to_string(WEXITSTATUS(status)) + ")";
    return "the engine is gone";
}

/* A helper has no exit of its own: the one the mailbox names ended the engine. */
inline std::string runner_text(int helper, const std::string& card) {
    return "helper " + std::to_string(helper) + " (card " + card + ") failed and the engine stopped with it";
}

/* What the client is told: the helper that failed, else the refusal that stopped the engine, else the engine's own end. */
inline std::string cause_text(int status, const std::optional<std::string>& runner, const std::optional<Refused>& refused) {
    if (runner) return *runner;
    if (refused)
        return "helper " + std::to_string(refused->helper) + " refused a request (status " +
               std::to_string(refused->status) + ")";
    return exit_text(status);
}

} // namespace bc::serving::session
