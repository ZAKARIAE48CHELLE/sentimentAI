"""Sign-in, sign-out, roles and user accounts."""
import pytest
from conftest import ENTRY, PASSWORDS, field, ok, open_page, page_text, press, sign_in
from streamlit.testing.v1 import AppTest


def fresh() -> AppTest:
    return AppTest.from_file(str(ENTRY), default_timeout=30).run()


def test_signed_out_shows_only_the_login_form():
    at = ok(fresh())
    assert [w.label for w in at.text_input] == ["Identifiant", "Mot de passe"]
    assert not at.sidebar.markdown


def test_wrong_password_and_empty_form():
    at = sign_in(fresh(), "admin", "wrong")
    assert at.error and "user" not in at.session_state
    assert "Saisissez" in sign_in(fresh(), "", "").error[0].value


def test_sign_in_then_out():
    at = ok(sign_in(fresh(), "analyst", PASSWORDS["analyst"]))
    assert "analyst" in at.sidebar.markdown[0].value and at.title[0].value == "Classer un avis"
    at = press(at, "Déconnexion")
    assert at.title[0].value == "Avis clients" and "token" not in at.session_state


def test_expired_session_returns_to_login():
    at = open_page("analyst", "historique")
    at.session_state["token"] = "not-a-token"
    at.run()
    assert at.title[0].value == "Avis clients" and "expiré" in at.warning[0].value


def test_analyst_cannot_open_the_users_page():
    at = sign_in(fresh(), "analyst", PASSWORDS["analyst"])
    with pytest.raises(ValueError):
        at.switch_page("app_pages/utilisateurs.py").run()


def test_admin_creates_and_deactivates_a_user():
    at = open_page("admin", "utilisateurs")
    field(at.text_input, "Identifiant").set_value("nadia")
    field(at.text_input, "Mot de passe (8 car. min.)").set_value("court")
    at = press(at, "Créer")
    assert at.error, "a short password is refused"
    assert field(at.text_input, "Identifiant").value == "nadia", "the form keeps what was typed"
    field(at.text_input, "Mot de passe (8 car. min.)").set_value("assez-long-1")
    at = ok(press(at, "Créer"))
    assert "nadia" in at.success[0].value and field(at.text_input, "Identifiant").value == ""

    ok(sign_in(fresh(), "nadia", "assez-long-1"))
    at = ok([b for b in at.button if b.label == "Désactiver"][-1].click().run())
    assert "inactif" in page_text(at)
    assert sign_in(fresh(), "nadia", "assez-long-1").error
