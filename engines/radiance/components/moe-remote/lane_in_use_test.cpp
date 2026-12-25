#include "lane_in_use.h"

#include <cstdio>

using r3::lane_in_use::Choice;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)

int main() {
    Choice c;
    CHECK(c.main == 0);
    /* Nothing changes before the window is full. */
    CHECK(c.finished(1, 95, 96) == 0);
    CHECK(c.finished(1, 1, 96) == 1);
    /* The window starts again. */
    CHECK(c.total == 0 && c.seen[1] == 0);
    /* Half is not more than half: the main class stays. */
    c.finished(0, 48, 96);
    CHECK(c.finished(2, 48, 96) == 1);
    /* No class above half: it stays. */
    c.finished(0, 40, 96);
    c.finished(2, 40, 96);
    CHECK(c.finished(3, 16, 96) == 1);
    /* More than half, among three. */
    c.finished(0, 20, 96);
    c.finished(2, 60, 96);
    CHECK(c.finished(3, 16, 96) == 2);
    /* Several completions seen at once may pass the window. */
    CHECK(c.finished(3, 200, 96) == 3);
    /* A class that is none of the small ones changes nothing. */
    CHECK(c.finished(4, 1000, 96) == 3 && c.total == 0);
    return failures ? 1 : 0;
}
