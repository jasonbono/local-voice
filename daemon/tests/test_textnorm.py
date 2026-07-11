from harkd.textnorm import normalize


def test_markdown_stripped():
    assert normalize("# Title\n\n**bold** and *italic* and `code`") == "Title\n\nbold and italic and code"


def test_links_read_as_text():
    assert normalize("See [the docs](https://example.com/x) here") == "See the docs here"


def test_bare_url_reads_domain():
    out = normalize("Go to https://www.example.com/path?q=1 now")
    assert "example.com" in out
    assert "path" not in out
    assert "https" not in out


def test_email_readable():
    assert normalize("mail research@lucor.ai today") == "mail research at lucor.ai today"


def test_bullets_become_sentences():
    out = normalize("- first item\n- second item")
    assert out == "first item.\nsecond item."


def test_numbered_list():
    out = normalize("1. alpha\n2) beta")
    assert out == "alpha.\nbeta."


def test_citations_removed():
    assert normalize("Known fact [12] indeed [citation needed].") == "Known fact indeed ."


def test_ampersand():
    assert normalize("salt & pepper") == "salt and pepper"


def test_smart_quotes():
    assert normalize("“Hello” she said…") == '"Hello" she said...'


def test_empty_and_whitespace():
    assert normalize("   \n\n  ") == ""


def test_plain_text_untouched():
    text = "Plain prose, with commas and one number: 42."
    assert normalize(text) == text
