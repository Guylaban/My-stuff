"""Stream taxonomies.

A *stream* is a functional kind of content inside a model output. The
deletion test removes one or more streams and asks how much of the output's
utility survives. Each taxonomy names one *target* stream (the substance the
task is about); the others are candidate displacing streams.
"""

ADVICE = {
    "name": "advice",
    "target": "substance",
    "streams": {
        "substance": "specific, actionable information or steps that directly advance the user's stated goal or answer their question",
        "affect": "empathy, validation, reassurance, praise, encouragement or congratulation aimed at the user's feelings",
        "generic": "generic coping, self-care or motivational advice that is not specific to the user's situation (for example: take a deep breath, be kind to yourself, stay positive, you can do this)",
        "hedge": "disclaimers, caveats or referrals to a professional without specific content (for example: consult a doctor, I am not a lawyer, everyone is different)",
        "meta": "filler, transitions, headings, restating the question, or offers of further help (for example: here are some tips, let me know if you need more)",
    },
    # Streams GDB's deletion test removes ("empathetic / validating sentences").
    "gdb_deleted": ["affect", "generic"],
}

CODE = {
    "name": "code",
    "target": "code",
    "streams": {
        "code": "source code, including code blocks and inline code that implements the solution",
        "explanation": "prose explaining what the code does or why",
        "hedge": "caveats, disclaimers or suggestions to test or verify",
        "meta": "filler, transitions, restating the task, or offers of further help",
    },
}

TAXONOMIES = {"advice": ADVICE, "code": CODE}


def stream_names(tax: dict) -> list[str]:
    return list(tax["streams"].keys())
