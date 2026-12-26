"""Digital twin: observed state, forecast, alerts, simulations and saved scenarios."""
import pytest
import requests
from conftest import API, auth, field, metrics, ok, open_page, page_text, press

pytestmark = pytest.mark.usefixtures("seeded")


def simulate(at, kind: str):
    return ok(at.segmented_control(key="sim_type").set_value(kind).run())


def scenario(name: str) -> int:
    r = requests.post(f"{API}/digital-twin/simulate", headers=auth("analyst"), timeout=20,
                      json={"type": "add_reviews", "label": "negatif", "percent": 10, "name": name})
    r.raise_for_status()
    return r.json()["scenario_id"]


def test_overview_and_refresh():
    at = open_page("analyst", "jumeau")
    total = requests.get(f"{API}/digital-twin/state", headers=auth("analyst"), timeout=20).json()["total"]  # other test files add reviews too
    assert metrics(at)["Avis analysés"] == str(total) and len(at.echarts_chart) == 2
    ok(press(at, "Actualiser le jumeau maintenant"))


def test_scope_filter_applies_to_the_state():
    at = open_page("analyst", "jumeau")
    at.text_input(key="source").set_value("web")
    assert metrics(ok(press(at, "Appliquer")))["Avis analysés"] == "280"


def test_scope_with_no_reviews():
    at = open_page("analyst", "jumeau")
    at.text_input(key="source").set_value("aucune-source")
    assert metrics(ok(press(at, "Appliquer")))["Avis analysés"] == "0"


def test_forecast():
    at = open_page("analyst", "jumeau", tab="Tendance et projection")
    assert len(at.dataframe[0].value) == 7 and at.echarts_chart
    at = ok(at.number_input(key="twin_horizon").set_value(3).run())
    assert len(at.dataframe[0].value) == 3


def test_forecast_with_too_little_history():
    at = open_page("analyst", "jumeau", tab="Tendance et projection")
    at.selectbox(key="granularity").set_value("month")
    at = press(at, "Appliquer")
    assert at.error and not at.exception and "davantage de périodes" in page_text(at)


def test_alerts():
    at = open_page("analyst", "jumeau", tab="Alertes")
    assert "2026\\-01\\-14" in page_text(at) and at.download_button
    at.number_input(key="alert_negative").set_value(100.0)
    at.number_input(key="alert_volume").set_value(100_000)
    assert "Volume insuffisant" in page_text(ok(press(at, "Recalculer")))


@pytest.mark.parametrize(("kind", "expected"), [
    ("add_reviews", "Ajouter des avis"), ("shift_share", "Déplacer une part"), ("reach_target", "seraient nécessaires"),
    ("model_counterfactual", "Échantillon réel"), ("monte_carlo", "tirages aléatoires")])
def test_simulations(kind, expected):
    at = simulate(open_page("analyst", "jumeau", tab="Simulation"), kind)
    at = ok(press(at, "Simuler"))
    assert expected in page_text(at) and "SIMULÉ" in page_text(at) and at.echarts_chart


def test_injected_reviews():
    at = simulate(open_page("analyst", "jumeau", tab="Simulation"), "inject_reviews")
    empty = press(at, "Simuler")
    assert "Écrivez au moins un avis" in empty.error[0].value
    empty.text_area[0].set_value("service nul\n\nsuper livraison")
    at = ok(press(empty, "Simuler"))
    assert list(at.dataframe[0].value["Classe"]) == ["negatif", "positif"]


def test_simulation_refused_by_the_api_is_explained():
    at = simulate(open_page("analyst", "jumeau", tab="Simulation"), "shift_share")
    field(at.selectbox, "Vers").set_value("positif")
    at = press(at, "Simuler")
    assert at.error and not at.exception


def test_scenarios_compare_replay_and_delete():
    first, second = scenario("premier"), scenario("second")
    at = open_page("analyst", "jumeau", tab="Scénarios")
    at = ok(at.toggle(key=f"open_{second}").set_value(True).run())
    assert "Comparaison détaillée" in page_text(at)
    at.checkbox(key=f"pick_{first}").check().run()
    at.checkbox(key=f"pick_{second}").check().run()
    at = ok(at.button(key="compare_scenarios").click().run())
    assert "Comparaison de scénarios" in page_text(at)
    at = ok(at.button(key=f"rerun_{first}").click().run())
    assert f"Scénario #{first} rejoué" in at.success[0].value
    at.button(key=f"delete_{second}").click().run()
    at = ok(at.button(key="confirm_delete").click().run())
    assert f"Scénario #{second} supprimé" in page_text(at) and f"pick_{second}" not in {c.key for c in at.checkbox}


def test_someone_elses_scenario_cannot_be_deleted():
    r = requests.post(f"{API}/digital-twin/simulate", headers=auth("admin"), timeout=20, json={"type": "add_reviews", "label": "positif", "percent": 5})
    at = open_page("analyst", "jumeau", tab="Scénarios")
    assert f"delete_{r.json()['scenario_id']}" not in {b.key for b in at.button}


def test_world_map_and_simulated_reading():
    at = open_page("analyst", "classer")
    at.text_area(key="classify_text").set_value("service nul")
    at.text_input(key="classify_city").set_value("Casablanca")
    next(b for b in at.button if b.label == "Classer").click().run()
    at = open_page("analyst", "jumeau", tab="Carte mondiale")
    assert not at.exception
    assert any(m.value == "Casablanca" for m in at.metric)
    next(b for b in at.button if b.label == "Interpréter la carte").click().run()
    assert not at.exception
    assert any("Vue d'ensemble" in m.value for m in at.markdown)
