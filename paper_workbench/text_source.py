"""Give pasted research notes stable page references in the corpus."""

from textwrap import TextWrapper

from paper_corpus import TEXT_SOURCE_CREATOR

MAX_TEXT_CHARS = 12_000


def text_pdf(title: str, text: str) -> bytes:
    import pymupdf

    wrapper = TextWrapper(width=48, expand_tabs=False, replace_whitespace=False, drop_whitespace=False)
    with pymupdf.open() as document:
        document.set_metadata({"title": title, "creator": TEXT_SOURCE_CREATOR})
        for section in text.expandtabs(4).split("\f"):
            lines = [line for paragraph in section.splitlines() for line in wrapper.wrap(paragraph) or [""]] or [""]
            for start in range(0, len(lines), 46):
                page = document.new_page()
                page.insert_text((48, 54), "\n".join(lines[start:start + 46]), fontname="china-s", fontsize=10,
                                 lineheight=1.5)
        document.embfile_add("source.txt", text.encode("utf-8"), filename="source.txt")
        return document.tobytes(garbage=3, deflate=True, no_new_id=True)
