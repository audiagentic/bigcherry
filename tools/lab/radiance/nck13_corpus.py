"""Write a reproducible held-out Nano corpus from a fixed local Git revision."""

import json
import subprocess

REVISION = "f836bd309f972fff970086d6a4bce920746a8100"
SOURCES = (
    "tools/lab/radiance/nck04_depth.py",
    "tools/bigcherry/campaign/planner.py",
    "tools/tests/lab/test_nck07_trial.py",
    "tools/bigcherry/core/context.py",
    "docs/reference/agents/WORKFLOW.md",
    "docs/reference/engines/radiance/models/qwen3.8-flash-next.md",
    "docs/guides/RADIANCE_EXTENSIONS.md",
    "docs/reference/testing/STANDARDIZED_PATCH_VALIDATION_CRITERIA.md",
)
DIALOGUE = (
    """User: My bicycle chain starts clicking on a climb, even on the middle sprocket. It was quiet before I replaced the rear wheel. How do I describe the problem at the workshop?
Assistant: Mention the wheel change first. Tell them whether the clicking happens once per pedal stroke or many times, and which gears make it louder.
User: Several times per turn. The chain also hesitates when I shift into a larger sprocket.
Assistant: Ask them to check the wheel seating, cassette spacing and indexing before replacing any parts. A short ride under load can reproduce what a repair stand misses.""",
    """Customer: I ordered two blue notebooks and one green notebook. The parcel has two green ones and a blue one. I need the missing blue copy by Friday.
Agent: I can arrange an exchange. Would you prefer collection from the shop or a delivery?
Customer: I can collect after six on Thursday. Is the station branch open?
Agent: It closes at seven. I will hold one blue copy at the counter and email a receipt. Bring just the spare green notebook with you.""",
    """Sam: We have six volunteers and only three tables. How should we run the book sale?
Jo: Pair people up. Give one table to children's books, one to fiction and one to everything else.
Sam: Who will take payment and restock the tables during lunch?
Jo: Move payment to the entrance. Four people can watch the tables in pairs of shifts while the fifth runs the till and the sixth brings boxes from storage.
Sam: Let's draw up a rota with names instead of assigning people on the day.""",
    """Editor: The passage about the storm reads like a weather report. Can we hear what the lighthouse keeper noticed?
Writer: She heard the cutlery slide into the sink before she heard the wind. The stairs shook as she climbed.
Editor: Start there. When do we learn that the radio has failed?
Writer: On the landing she presses the button twice. The green light stays dark. She wipes the salt off the contacts with her sleeve and tries one last time.""",
)
MATHS = (
    """A tank holds 360 litres. A pump adds 12 litres per minute while a drain removes 3 litres per minute. If the tank begins one quarter full, how long will it take to fill? Initially the tank contains 360 / 4 = 90 litres. The remaining volume is 270 litres. The net inflow is 12 - 3 = 9 litres per minute. Therefore the filling time is 270 / 9 = 30 minutes. Check that 90 + 30 times 9 equals 360.""",
    """Count the ways of choosing three distinct vertices of a regular octagon so that no two are adjacent. Mark one chosen vertex. Between consecutive chosen vertices there must be at least one unchosen vertex. The five unchosen vertices can be distributed among three positive gaps in six ways. There are eight choices for the marked vertex, and each triangle has three possible marks. Dividing 8 times 6 by 3 gives 16 triangles.""",
    """A bag has four red balls, three white balls and two black balls. Two are drawn without replacement. What is the probability that both are the same colour? There are 9 times 8 divided by 2, or 36 unordered pairs. The red pairs contribute six possibilities, the white pairs three and the black pair one. The probability is 10/36 = 5/18. The complementary event has probability 13/18.""",
    """Find the area enclosed by the graphs y = x squared and y = 2x. At an intersection x times (x - 2) vanishes, so the limits are zero and two. On that interval the line lies above the parabola. Integrating 2x minus x squared gives x squared minus x cubed over three. At two this is four minus eight thirds. Subtracting the value at zero leaves four thirds of a square unit.""",
)


def documents():
    for path in SOURCES:
        text = subprocess.check_output(["git", "show", f"{REVISION}:{path}"], text=True)
        yield path, text[:1800].rsplit("\n", 1)[0]
    for category, entries in (("chat", DIALOGUE), ("math", MATHS)):
        for i, text in enumerate(entries):
            yield f"{category}-{i}", text


if __name__ == "__main__":
    for source, prompt in documents():
        print(json.dumps({"source": source, "prompt": prompt}))
