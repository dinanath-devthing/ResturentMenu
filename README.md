# Restaurant Menu Assistant

A command-line restaurant assistant powered by the Google Gemini API. It recommends restaurants from the menu database in `prompt.txt`.

## Requirements

- Python 3.9 or later
- A Google Gemini API key

## Setup

Open PowerShell in the project directory and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Create a `.env` file in the project root and add your API key:

```dotenv
GEMINI_API_KEY=your_gemini_api_key
```

The `.env` file is ignored by Git and should not be committed. The model is configured in `main.py` as `gemini-2.5-flash`.

## Run

```powershell
python main.py
```

Ask a restaurant-related question and type `quit` or `exit` to stop.

## Tests

```powershell
python -m pytest
```
