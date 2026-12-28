"""Classify, import, statistics, history and model pages."""
import pytest
from conftest import field, metrics, ok, open_page, page_text, press


def classify(at, text, button="Classer"):
    at.text_area[0].set_value(text)
    return press(at, button)


def test_classify_then_correct():
    at = ok(classify(open_page("analyst", "classer"), "service nul"))
    assert "negatif" in at.subheader[0].value and "80,0 %" in page_text(at)
    assert len(at.echarts_chart) == 1
    at = ok(press(at, "positif"))
    assert "Correction enregistrée" in at.success[0].value


def test_low_confidence_and_empty_text():
    at = classify(open_page("analyst", "classer"), "peut-être bien")
    assert "Confiance faible" in at.warning[0].value
    at = classify(at, "   ")
    assert "Saisissez le texte" in at.error[0].value and not at.subheader


def test_choosing_another_model():
    at = open_page("analyst", "classer")
    at.selectbox(key="classify_model").set_value("sentiment-logreg-v4")
    assert "sentiment-logreg-v4" in page_text(ok(classify(at, "colis reçu")))


def test_compare_models_shows_disagreement_and_the_missing_model():
    at = ok(classify(open_page("analyst", "classer"), "colis reçu", "Comparer tous les modèles"))
    df = at.dataframe[0].value
    assert len(df) == 4 and "pas d'accord" in at.warning[0].value
    assert df["Confiance"].isna().sum() == 1


def test_import_reports_invalid_rows():
    at = open_page("analyst", "import_csv")
    assert next(b for b in at.button if b.label == "Importer").disabled
    at.file_uploader[0].upload("avis.csv", "text,date\nsuper,2026-02-01\n,2026-02-01\nnul,pas-une-date\nnul,2026-02-02\n".encode())
    at = ok(press(at.run(), "Importer"))
    m = metrics(at)
    assert (m["Lignes"], m["Valides"], m["Invalides"]) == ("4", "2", "2")
    assert len(at.dataframe[0].value) == 2 and list(at.dataframe[1].value["Classe"]) == ["positif", "negatif"]


def test_import_without_text_column_is_refused():
    at = open_page("analyst", "import_csv")
    at.file_uploader[0].upload("avis.csv", b"avis\nsuper\n")
    at = press(at.run(), "Importer")
    assert at.error and not at.exception


def test_statistics_and_filters(seeded):
    at = open_page("admin", "statistiques")
    total = metrics(at)["Total avis"]
    assert len(at.echarts_chart) == 3
    at.selectbox(key="stats_source").set_value("web")
    at.selectbox(key="stats_granularity").set_value("week")
    at = ok(press(at, "Appliquer"))
    assert metrics(at)["Total avis"] != total
    at.date_input(key="stats_from").set_value("2030-01-01")
    at = ok(press(at, "Appliquer"))
    assert "Aucune donnée" in at.info[0].value


def test_history_pages_filters_and_export(seeded):
    at = open_page("analyst", "historique")
    at.text_input(key="history_job").set_value(str(seeded["job_id"]))
    at = ok(press(at, "Appliquer"))
    assert "560 résultats · 1–20" in at.caption[1].value
    at = ok(at.pagination[0].set_value(2).run())
    assert "21–40" in at.caption[1].value
    at.selectbox(key="history_label").set_value("negatif")
    at = ok(press(at, "Appliquer"))
    assert "1–20" in at.caption[1].value and set(at.dataframe[0].value["Classe"]) == {"negatif"}
    at = ok(press(at, "Préparer l'export CSV"))
    assert at.download_button[0].label == "Télécharger historique.csv"


def test_only_admins_can_see_everyone(seeded):
    assert not open_page("analyst", "historique").checkbox
    at = open_page("admin", "historique")
    at.checkbox(key="history_all").check()
    assert "analyst" in set(ok(press(at, "Appliquer")).dataframe[0].value["Utilisateur"])


@pytest.mark.parametrize("version", ["sentiment-xlmr-v3", "sentiment-ensemble-v4", "sentiment-logreg-v4", "sentiment-v4"])
def test_model_page(version):
    at = open_page("analyst", "modele")
    at = ok(field(at.selectbox, "Détails du modèle").set_value(version).run())
    assert f"Métriques — {version}" in [s.value for s in at.subheader]
    assert metrics(at)["F1 macro (principale)"].startswith("0,")
    assert "✖ indisponible" in page_text(at)
