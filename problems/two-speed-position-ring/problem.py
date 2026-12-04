from hee.primitives.programs import Input

FORMALIZER = "@Cbphcr"
AGENT = "Claude Code (Opus 5.5) + OpenAI Codex (gpt-6.2-astra)"
CLAIM = "exists"


def domain(x: Input) -> bool:
    return (
        not x.text
        and x.n <= 50
        and len(set(x.ints)) == x.n
        and all(0 <= i < 101 for i in x.ints)
    )


def check(x: Input) -> bool:
    marked = set(x.ints)
    words = []
    for stride in (1, 2):
        for start in range(101):
            word = 0
            for t in range(29):
                position = (start + stride * t) % 101
                word = 2 * word + (position in marked)
            if any(bin(word ^ previous).count("1") < 9 for previous in words):
                return False
            words.append(word)
    return True
