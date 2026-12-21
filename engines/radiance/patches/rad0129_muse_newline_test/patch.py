"""GLM02 regression for streamed and complete Muse calls on the upstream parser."""
from bigcherry.patcher import Edit, FilePatch

RATIONALE = "Exercise the captured newline before EOM beside the upstream parallel-call cases."

PATCHES = (
    FilePatch(
        path='tests/chatparse_test.cpp', language="none",
        description="BigCherry: the reply shape seen on the cards.",
        edits=(
            Edit(id="bc-muse-newline-test", mode="replace", expect_matches=1, rationale=RATIONALE, max_span_lines=2,
                 anchor='TEST\\(muse_15_parallel_calls_direct_calls_and_commentary_strip_channel_headers\\)\\ \\{\\\n',
                 text='/* BigCherry, GLM02 window F: the shape that reached `content` at 2.11.0, a newline between a call and the next channel\'s `<|eom|>`. */\nTEST(muse_15_two_calls_with_a_newline_before_eom_keep_content_empty) {\n    const auto rp = muse_parser(true);\n    REQUIRE(rp);\n    const std::string call =\n        "<|start|>assistant to=read<|message|><atem:function_calls>\\n<atem:invoke name=\\"read\\">\\n"\n        "<atem:parameter name=\\"path\\">a.txt</atem:parameter>\\n</atem:invoke>\\n</atem:function_calls>\\n";\n    const std::string reply = " to=self<|message|>Two calls.<|eom|>" + call + "<|eom|>" + call + "<|eot|>";\n    const ReplyMessage m = reply_parse(*rp, reply);\n    CHECK_EQ(m.content, std::string());\n    CHECK_EQ(m.reasoning, std::string("Two calls."));\n    REQUIRE_EQ(m.calls.size(), (size_t)2);\n    const std::string e = stream_all(*rp, reply);\n    CHECK(e.empty());\n}\n\nTEST(muse_15_parallel_calls_direct_calls_and_commentary_strip_channel_headers) {\n',
                 guard='TEST\\(muse_15_two_calls_with_a_newline_before_eom_keep_content_empty\\)'),
        ),
    ),
)
