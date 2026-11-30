"""Bremsscheiben-Thermoanalyse: Physikmodell, Parameterdateien, Sensitivität und Streamlit-Oberfläche.

Module:
    model        Physikalischer Kern (Längsdynamik, Wärmeübertragung, Werkstoffe, Ermüdung, Prüfzyklen, CLI)
    params_io    Parameter als JSON speichern und laden (mit Schemaprüfung)
    sensitivity  Ein-Faktor-Sensitivität, Streuung über Seeds, Tornado-Diagramm
    ui           Streamlit-Oberfläche (Start über app.py im Projektordner)
"""

__version__ = "4.0.0"
