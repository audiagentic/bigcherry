#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace bc::recorder {

enum class Type { I64, U64, F64, Bool };
enum class Kind { Counter, Gauge };
enum class Phase { Prefill, Decode, Other };
enum class Better { Higher, Lower, Neutral };
enum class Status { Ok, Unavailable, Error, Oversize, NotReached };
enum class Reason {
    SnapshotError, NotReady, NotRegistered, ProcessExited, Timeout,
    OverBudget, InvalidPayload, InvalidDeclaration, CounterReset,
    CaptureIncomplete,
};

struct FieldDecl {
    std::string name;
    Type type;
    std::string unit;
    Kind kind;
    Phase phase;
    Better better;
    bool comparable = false;
};

struct ProviderDecl {
    std::string ns;
    uint64_t data_version = 1;
    std::vector<FieldDecl> fields;
};

using Value = std::variant<int64_t, uint64_t, double, bool>;

struct Outcome {
    Status status = Status::Ok;
    Reason reason = Reason::SnapshotError; // Only serialized for non-OK status.
};

// A writer stages a provider's values. Invalid set attempts poison the whole
// provider, even when the provider ignores the returned false.
class SnapshotWriter {
public:
    explicit SnapshotWriter(const ProviderDecl& declaration);
    bool set(std::size_t declared_field_index, Value value) noexcept;
    bool valid() const noexcept { return valid_; }

private:
    friend class Registry;
    const ProviderDecl& declaration_;
    std::vector<std::optional<Value>> values_;
    bool valid_ = true;
};

class Provider {
public:
    virtual ~Provider() = default;
    virtual ProviderDecl declaration() const = 0;
    virtual Outcome snapshot(SnapshotWriter& writer) = 0;
};

// Startup-only registry; provider and registry lifetimes extend past all
// captures. Registration/freeze must finish on one thread before ready; after
// freeze, captures are concurrent and read-only apart from the sequence atomic.
// No timers, polling, background threads or scheduler-step hooks.
class Registry {
public:
    // The caller must supply its actual HTTP/owner byte budget, and immutable
    // process/model identity. No guessed built-in transport limit.
    Registry(uint64_t engine_instance, uint64_t generation,
             std::string model_instance, std::size_t json_budget_bytes);

    void register_provider(Provider& provider);
    void freeze();
    bool frozen() const noexcept { return frozen_; }
    std::size_t worst_case_serialized_size() const;
    std::string capture(bool final = false) const;

private:
    struct Entry {
        Provider* provider;
        ProviderDecl declaration;
    };

    std::vector<Entry> entries_;
    uint64_t engine_instance_;
    uint64_t generation_;
    std::string model_instance_;
    uint64_t process_start_ns_;
    std::size_t budget_bytes_;
    std::size_t maximum_bytes_ = 0;
    bool frozen_ = false;
    mutable std::atomic<uint64_t> sequence_{0};
};

} // namespace bc::recorder
