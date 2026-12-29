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
    "subtotal": 15.5, "discount": 1.0, "tax": 1.24, "tip": None, "total": 15.74,
}


class FakeClient:
    """Stands in for openai.OpenAI: records each request, returns the scripted JSON."""

    def __init__(self, reply=TRANSCRIPTION, fail_on_calls=()):
        self.requests, self.reply, self.fail_on_calls = [], reply, fail_on_calls
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if len(self.requests) in self.fail_on_calls:
            raise RuntimeError("invented API error")
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(self.reply)))])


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
    assert label["currency"] == "USD" and label["has_discount"] is True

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
    client = FakeClient(fail_on_calls=(2,))   # the second image, b.png

    code, output, _ = run(private_dir, "--yes", client=client)

    assert code == 1
    assert sorted(p.name for p in (private_dir / "labels").iterdir()) == ["a.json", "c.json"]
    text = "\n".join(output)
    assert "b: failed (RuntimeError)" in text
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
