// GLM15 6c. All quantities are BF16 elements except the explicitly named bytes.
// For 64/64/0 the two nonempty shards must each contain whole 256-element
// waves. Other sizes keep the plain split, including odd numbers of waves.
struct BcCoded3 {
    long long minimum = 0;
    long long plain_bytes = 0;

    bool eligible(long long elements, const int* weights, int limit) const {
        return minimum > 0 && elements >= minimum && elements % 512 == 0 &&
               limit >= 4 && weights && weights[0] == 64 && weights[1] == 64 && weights[2] == 0;
    }

    // Use the largest eligible shard, in 16-byte words. Both regions have
    // room for a raw shadow. Bound the 32-bit device offsets and six slots.
    long bytes(long long elements) const {
        if (!minimum || elements < minimum) return 0;
        if (elements > 0x7fffffffLL) return -1;
        const long shard = (long)(elements / 512) * 32;
        const long shadow = (12 * shard + shard / 8 + 15) & ~15L;
        return 2 * ((shadow + 16 * shard + 255) & ~255L);
    }
};
