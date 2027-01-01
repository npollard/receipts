"""draft_labels with a fake OpenAI client on invented images in tmp_path."""

import json
from types import SimpleNamespace

import pytest
from PIL import Image

import eval.draft_labels as draft_labels
from eval.labels import read_label

TRANSCRIPTION = {
    "merchant": "Maple Corner Bakery", "date": "2026-03-14",
    "items": [{"name": "Sourdough Loaf", "quantity": 1, "price": 6.5},
              {"name": "Oat Latte", "quantity": 2, "price": 9.0}],
    "subtotal": 15.5, "order_credit": 1.0, "tax": 1.24, "tip": None, "total": 15.74, "has_savings": True,
}


def response(content, finish_reason="stop", refusal=None, usage=(1000, 200)):
    """A chat.completions response shaped like the OpenAI SDK's."""
    return SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=finish_reason,
                                 message=SimpleNamespace(content=content, refusal=refusal))],
        usage=SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1]))


class FakeClient:
    """Stands in for openai.OpenAI: records each request; replies from `script` (by call number,
    1-based: a response or an exception), else the good transcription."""

    def __init__(self, reply=TRANSCRIPTION, fail_on_calls=(), script=None):
        self.requests, self.reply, self.fail_on_calls = [], reply, fail_on_calls
        self.script = script or {}
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        call = len(self.requests)
        if call in self.fail_on_calls:
            raise RuntimeError("invented API error")
        step = self.script.get(call)
        if isinstance(step, Exception):
            raise step
        return step if step is not None else response(json.dumps(self.reply))


@pytest.fixture
def private_dir(tmp_path):
    images = tmp_path / "private" / "images"
    images.mkdir(parents=True)
    for name, format in (("a.jpg", "JPEG"), ("b.png", "PNG"), ("c.jpg", "JPEG"), ("d.gif", "GIF")):
        Image.new("RGB", (30, 20), "white").save(images / name, format=format)
    (images / "notes.txt").write_text("not an image")
    return tmp_path / "private"


def run(private_dir, *args, client=None, answer="n"):
    output, prompts = [], []

    def confirm(prompt):
        prompts.append(prompt)
        return answer

    code = draft_labels.main(["--data-dir", str(private_dir), *args], client=client,
                             confirm=confirm, log=output.append)
    return code, output, prompts


def test_drafts_are_written_unverified(private_dir):
    client = FakeClient()

    code, output, prompts = run(private_dir, "--yes", client=client)

    assert code == 0 and prompts == []
    assert sorted(p.name for p in (private_dir / "labels").iterdir()) == ["a.json", "b.json", "c.json"]
    label = read_label(private_dir / "labels" / "a.json", default_currency="USD")
    assert label["verified"] is False and label["draft_model"] == "gpt-4o"
    assert label["merchant"] == "Maple Corner Bakery" and label["date"] == "2026-03-14"
    assert [str(item["price"]) for item in label["items"]] == ["6.5", "9.0"]
    assert str(label["total"]) == "15.74" and label["tip"] is None
    assert label["currency"] == "USD" and label["has_savings"] is True

    request = client.requests[0]
    assert request["model"] == "gpt-4o"
    assert request["response_format"]["json_schema"]["strict"] is True
    assert request["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    # the PNG is decoded and sent as JPEG too
    assert client.requests[1]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_existing_labels_are_never_overwritten(private_dir):
    labels = private_dir / "labels"
    labels.mkdir()
    (labels / "b.json").write_text('{"verified": true, "items": []}')
    client = FakeClient()

    run(private_dir, "--yes", client=client)

    assert (labels / "b.json").read_text() == '{"verified": true, "items": []}'
    assert len(client.requests) == 2   # b.png was not even sent

    assert draft_labels.write_new(labels / "b.json", {"verified": False}) is False
    assert (labels / "b.json").read_text() == '{"verified": true, "items": []}'


def test_cost_prompt_and_cancel(private_dir):
    client = FakeClient()

    code, output, prompts = run(private_dir, client=client, answer="n")

    assert code == 1 and client.requests == []
    assert "3 image(s) to draft with gpt-4o: rough cost $0.03" in output[0]
    assert prompts == ["Continue? [y/N] "]
    assert not (private_dir / "labels").exists()


def test_confirm_yes_limit_and_model(private_dir):
    client = FakeClient()

    code, output, _ = run(private_dir, "--limit", "1", "--model", "gpt-4o-2024-11-20", client=client, answer="y")

    assert code == 0 and len(client.requests) == 1
    assert client.requests[0]["model"] == "gpt-4o-2024-11-20"
    assert [p.name for p in (private_dir / "labels").iterdir()] == ["a.json"]
    assert "1 image(s)" in output[0]


def test_a_failed_image_does_not_stop_the_rest_and_output_names_files_only(private_dir):
    client = FakeClient(fail_on_calls=(2, 3))   # both attempts for the second image, b.png

    code, output, _ = run(private_dir, "--yes", client=client)

    assert code == 1
    assert sorted(p.name for p in (private_dir / "labels").iterdir()) == ["a.json", "c.json"]
    text = "\n".join(output)
    assert "b: attempt 1 failed: api_error (finish_reason=None, output_tokens=0); retrying" in text
    assert "b: attempt 2 failed: api_error" in text
    for secret in ("Maple", "Sourdough", "Latte", "2026-03-14", "15.74", "6.5"):
        assert secret not in text


def test_nothing_to_do(tmp_path):
    code, output, prompts = run(tmp_path / "empty", client=FakeClient())

    assert code == 0 and prompts == [] and output[0].startswith("No unlabeled images")


def test_heic_photos_are_drafted_and_sent_as_jpeg(tmp_path):
    import pillow_heif

    images = tmp_path / "private" / "images"
    images.mkdir(parents=True)
    pillow_heif.from_pillow(Image.new("RGB", (30, 20), "white")).save(str(images / "IMG_0001.HEIC"))
    client = FakeClient()

    code, _, _ = run(tmp_path / "private", "--yes", client=client)

    assert code == 0
    assert (tmp_path / "private" / "labels" / "IMG_0001.json").exists()
    url = client.requests[0]["messages"][0]["content"][1]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")


# -- failures, retries, debug files, tokens ----------------------------------------------------

SECRET_REPLY = '{"merchant": "Maple Corner Bakery", "items": [{"name": "Sourdough Loaf", "price": 6.5'


@pytest.fixture
def one_image(tmp_path):
    images = tmp_path / "private" / "images"
    images.mkdir(parents=True)
    Image.new("RGB", (30, 20), "white").save(images / "r1.jpg", format="JPEG")
    return tmp_path / "private"


class BadRequest(Exception):
    status_code = 400


class ServerError(Exception):
    status_code = 500


FAILURES = {
    "length": lambda: response(SECRET_REPLY + " " * 50, finish_reason="length", usage=(1100, 4096)),
    "refusal": lambda: response(None, refusal="Invented refusal about Maple Corner Bakery", usage=(1100, 12)),
    "empty": lambda: response("   ", usage=(1100, 1)),
    "invalid_json": lambda: response("Maple Corner Bakery Sourdough Loaf 6.50", usage=(1100, 9)),
}


@pytest.mark.parametrize("kind", sorted(FAILURES))
def test_each_failure_kind_is_reported_without_the_reply(one_image, kind):
    client = FakeClient(script={1: FAILURES[kind](), 2: FAILURES[kind]()})

    code, output, _ = run(one_image, "--yes", client=client)

    text = "\n".join(output)
    reply = FAILURES[kind]()
    finish, tokens = reply.choices[0].finish_reason, reply.usage.completion_tokens
    assert code == 1 and len(client.requests) == 2
    assert f"r1: attempt 1 failed: {kind} (finish_reason={finish}, output_tokens={tokens}); retrying" in text
    assert f"r1: attempt 2 failed: {kind} (finish_reason={finish}, output_tokens={tokens})" in text
    for secret in ("Maple", "Sourdough", "6.5", "Invented refusal"):
        assert secret not in text
    assert not (one_image / "labels" / "r1.json").exists()

    debug = (one_image / "debug" / "r1.txt").read_text()
    assert f"=== attempt 1: {kind}" in debug and f"=== attempt 2: {kind}" in debug
    raw = reply.choices[0].message.refusal or reply.choices[0].message.content
    assert debug.count(raw) == 2
    assert f"Raw replies of 1 image(s) with failed attempts: {one_image / 'debug'}" in text


def test_a_retry_that_succeeds_writes_the_label_and_counts_both_attempts(one_image):
    client = FakeClient(script={1: FAILURES["length"]()})

    code, output, _ = run(one_image, "--yes", client=client)

    text = "\n".join(output)
    assert code == 0 and len(client.requests) == 2
    assert "r1: attempt 1 failed: length" in text and "r1: draft written" in text
    assert read_label(one_image / "labels" / "r1.json", default_currency="USD")["verified"] is False
    assert "Tokens: 2100 input / 4296 output" in text          # 1100 + 1000, 4096 + 200
    assert (one_image / "debug" / "r1.txt").exists()            # the failed attempt is still kept
    assert "Drafts written: 1; failed: 0." in text


def test_an_invalid_request_is_not_retried_but_a_server_error_is(one_image):
    rejected = FakeClient(script={1: BadRequest("invented bad request")})
    code, output, _ = run(one_image, "--yes", client=rejected)
    assert code == 1 and len(rejected.requests) == 1
    assert "r1: attempt 1 failed: api_error (finish_reason=None, output_tokens=0)" in output[1]
    assert "retrying" not in output[1]
    assert "BadRequest (status 400)" in (one_image / "debug" / "r1.txt").read_text()

    flaky = FakeClient(script={1: ServerError("invented outage")})
    code, _, _ = run(one_image, "--yes", client=flaky)
    assert code == 0 and len(flaky.requests) == 2


def test_token_totals_cost_and_max_tokens(private_dir):
    client = FakeClient()

    code, output, _ = run(private_dir, "--yes", client=client)

    assert code == 0 and len(client.requests) == 3
    assert all(request["max_tokens"] == 4096 for request in client.requests)
    assert "Tokens: 3000 input / 600 output; estimated cost $0.0135" in "\n".join(output)
    assert draft_labels.estimate_cost(1_000_000, 1_000_000) == pytest.approx(12.50)
    assert not (private_dir / "debug").exists()


def test_a_rerun_sends_only_images_without_a_label(one_image):
    run(one_image, "--yes", client=FakeClient(script={1: FAILURES["empty"](), 2: FAILURES["empty"]()}))
    first = (one_image / "images" / "r0.jpg")
    Image.new("RGB", (30, 20), "white").save(first, format="JPEG")
    (one_image / "labels").mkdir(exist_ok=True)
    (one_image / "labels" / "r0.json").write_text('{"verified": true, "items": []}')
    client = FakeClient()

    code, output, _ = run(one_image, "--yes", client=client)

    assert code == 0 and len(client.requests) == 1        # only r1, which failed before
    assert (one_image / "labels" / "r0.json").read_text() == '{"verified": true, "items": []}'
    assert (one_image / "labels" / "r1.json").exists()


# -- upload size ---------------------------------------------------------------------------------

def sent_size(request):
    import base64, io
    url = request["messages"][0]["content"][1]["image_url"]["url"]
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).size


def test_large_photos_are_sent_at_2048_and_small_ones_unchanged(tmp_path):
    images = tmp_path / "private" / "images"
    images.mkdir(parents=True)
    Image.new("RGB", (4000, 3000), "white").save(images / "a_large.jpg", format="JPEG")
    Image.new("RGB", (3000, 4000), "white").save(images / "b_portrait.png", format="PNG")
    Image.new("RGB", (1000, 800), "white").save(images / "c_small.jpg", format="JPEG")
    client = FakeClient()

    run(tmp_path / "private", "--yes", client=client)

    assert [sent_size(request) for request in client.requests] == [(2048, 1536), (1536, 2048), (1000, 800)]


# -- savings rule, retry temperature -------------------------------------------------------------

@pytest.mark.parametrize("kind, retry_temperature", [
    ("length", 0.7), ("refusal", 0), ("empty", 0), ("invalid_json", 0)])
def test_a_length_failure_retries_warmer_and_others_at_zero(one_image, kind, retry_temperature):
    client = FakeClient(script={1: FAILURES[kind]()})

    code, output, _ = run(one_image, "--yes", client=client)

    assert code == 0
    assert [request["temperature"] for request in client.requests] == [0, retry_temperature]
    retry_line = next(line for line in output if "attempt 1 failed" in line)
    assert retry_line.endswith("; retrying at temperature 0.7" if kind == "length" else "; retrying")


def test_an_api_error_retries_at_zero(one_image):
    client = FakeClient(script={1: ServerError("invented outage")})

    run(one_image, "--yes", client=client)

    assert [request["temperature"] for request in client.requests] == [0, 0]


def test_prompt_states_the_savings_rule(tmp_path):
    prompt = draft_labels.PROMPT
    request_prompt = lambda client: client.requests[0]["messages"][0]["content"][0]["text"]

    for phrase in ("after any savings printed", "You Pay", "coupon line", "not items",
                   "names no item", "positive amount", "Bottle deposits and bag fees are items",
                   "once per time it is printed", "minus order_credit plus tax plus tip should equal the total",
                   "has_savings is true when the receipt shows any savings at all"):
        assert phrase in prompt, phrase
    client = FakeClient()
    image = tmp_path / "tiny.png"
    Image.new("RGB", (4, 4)).save(image, format="PNG")
    draft_labels.transcribe(client, image, "gpt-4o")
    assert request_prompt(client) == prompt


def test_drafts_use_only_the_new_field_names(one_image):
    reply = {**TRANSCRIPTION, "order_credit": None, "has_savings": True}   # savings already in item prices
    client = FakeClient(reply=reply)

    run(one_image, "--yes", client=client)

    written = json.loads((one_image / "labels" / "r1.json").read_text())
    assert written["has_savings"] is True and written["order_credit"] is None
    assert "discount" not in written and "has_discount" not in written
    schema = client.requests[0]["response_format"]["json_schema"]["schema"]
    assert "order_credit" in schema["required"] and "has_savings" in schema["required"]
    assert "discount" not in schema["properties"]


def test_a_credit_alone_marks_savings(one_image):
    client = FakeClient(reply={**TRANSCRIPTION, "order_credit": 3.0, "has_savings": False})

    run(one_image, "--yes", client=client)

    written = json.loads((one_image / "labels" / "r1.json").read_text())
    assert written["order_credit"] == "3.0" and written["has_savings"] is True
