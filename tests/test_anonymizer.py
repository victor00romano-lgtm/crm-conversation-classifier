"""Anonymizer regressions. All texts below are invented."""
import pytest

from anonymizer import mask_at, names_regex, scrub_regex


def scrub(text, **kw):
    return scrub_regex(text, **kw)[0]


def test_email_becomes_tag_with_no_user_leftover():
    out = scrub("meu email e fulano.teste@outlook.com obrigado")
    assert "[EMAIL]" in out and "fulano" not in out and "outlook" not in out


def test_email_containing_participant_name():
    # regression: a name inside an e-mail must not leave the e-mail exposed
    out = scrub("escreva para maria.souza@outlook.com", names=["Maria Souza"])
    low = out.lower()
    assert "maria" not in low and "souza" not in low and "@" not in out


def test_contact_named_period_keeps_domains():
    # regression: a participant named "." became the pattern \. and replaced every period between words
    out = scrub("meu email e fulano@outlook.com e o site e outlook.com", names=[".", " . "])
    assert "[NOME]" not in out and "outlook[NOME]com" not in out
    assert "@" not in out


def test_names_without_letters_are_ignored():
    assert names_regex([".", "12", "-", " "]) is None


@pytest.mark.parametrize("txt", ["segue @professora_fake", "me chama no @ fake", "a@b", "x @", "@@@"])
def test_everything_with_at_sign_is_masked(txt):
    out, _ = mask_at(txt)
    assert "@" not in out


def test_handle_and_email_get_their_own_tags():
    out, c = mask_at("@perfil_fake e tambem fulano@dominio.com")
    assert c["CONTA"] == 1 and c["EMAIL"] == 1


def test_ids_phones_zipcodes_masked():
    out = scrub("cpf 123.456.789-09 tel (31) 91234-5678 cep 30000-000")
    assert "[CPF]" in out and "[TELEFONE]" in out and "[CEP]" in out
    assert "123.456" not in out and "91234" not in out


def test_long_number_masked_price_kept():
    out = scrub("o curso custa 297 reais, protocolo 1234567890")
    assert "297" in out and "1234567890" not in out


def test_name_without_accent_and_diminutive():
    out = scrub("oi jose, falei com a Taynazinha", names=["José", "Tayná"])
    assert "jose" not in out.lower() and "taynazinha" not in out.lower()
    assert out.count("[NOME]") == 2


def test_url_masked():
    out = scrub("veja https://exemplo.fake/pagina?id=1 e www.exemplo.fake")
    assert "exemplo" not in out


def test_whole_word_names_regex_skips_prefix():
    exato = names_regex(["rafa"], flex_min=99)
    assert exato.sub("[NOME]", "oi rafa, tudo bem?") == "oi [NOME], tudo bem?"
    assert exato.sub("[NOME]", "o rafael chegou") == "o rafael chegou"
    assert exato.sub("[NOME]", "rafalestar") == "rafalestar"
    # the old (flexible) mode is still available for nicknames
    assert names_regex(["rafa"]).sub("[NOME]", "o rafael chegou") == "o [NOME] chegou"
