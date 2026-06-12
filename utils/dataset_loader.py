"""Robust CSV loading helpers with multiple encoding fallbacks."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st


SUPPORTED_ENCODINGS = ["utf-8", "latin1", "ISO-8859-1"]


def load_dataset(uploaded_file: Any) -> tuple[pd.DataFrame | None, str | None, list[str]]:
    """Load a CSV file safely by trying common business-dataset encodings.

    Returns the loaded dataframe, the successful encoding, and status messages.
    The function never raises encoding errors to the Streamlit app.
    """
    messages: list[str] = []
    errors: list[str] = []

    if uploaded_file is None:
        return None, None, ["No file was provided."]

    for encoding in SUPPORTED_ENCODINGS:
        try:
            uploaded_file.seek(0)
            dataframe = pd.read_csv(uploaded_file, encoding=encoding)
            messages.append(f"Dataset loaded successfully using {encoding} encoding.")
            return dataframe, encoding, messages
        except UnicodeDecodeError as error:
            errors.append(f"{encoding}: {error}")
        except Exception as error:
            errors.append(f"{encoding}: {error}")

    st.error(
        "Could not load the CSV file. The file may be corrupted, password protected, or saved in an unsupported format."
    )
    with st.expander("Technical loading details"):
        for error in errors:
            st.write(error)
    return None, None, messages

