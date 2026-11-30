import os
import json
import imaplib
import email
from email.header import decode_header
import feedparser
import requests
import asyncio
import edge_tts
import numpy as np
import time
from datetime import datetime, timezone, timedelta
from google import genai
from google.genai import types

# --- CONFIGURAZIONE ---
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY")
NTFY_TOPIC = os.environ.get("NTFY_TOPIC_MONDO") or os.environ.get("NTFY_TOPIC")

GMAIL_INDIRIZZO = os.environ.get("GMAIL_INDIRIZZO")
GMAIL_PASSWORD_APP = os.environ.get("GMAIL_PASSWORD_APP")
EMAIL_ESCLUDI = [x.strip().lower() for x in os.environ.get("EMAIL_ESCLUDI", "noreply,no-reply,newsletter").split(",") if x.strip()]

LAT = os.environ.get("LATITUDINE", "43.4858")   # Default: Osimo
LON = os.environ.get("LONGITUDINE", "13.4822")

client = genai.Client(api_key=GEMINI_API_KEY)


# --- 1. METEO (Open-Meteo gratuito, no API key) ---
def ottieni_meteo():
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={LAT}&longitude={LON}"
            "&current=temperature_2m,apparent_temperature,precipitation,weather_code"
            "&daily=temperature_2m_max,temperature_2m_min,precipitation_probability_max"
            "&timezone=Europe%2FRome&forecast_days=1"
        )
        r = requests.get(url, timeout=8).json()
        curr = r["current"]
        daily = r["daily"]
        return (
            f"Temperatura attuale {curr['temperature_2m']} gradi (percepita {curr['apparent_temperature']}). "
            f"Massima prevista {daily['temperature_2m_max'][0]} gradi, minima {daily['temperature_2m_min'][0]}. "
            f"Probabilità di pioggia {daily['precipitation_probability_max'][0]}%."
        )
    except Exception as e:
        print(f"Errore meteo: {e}")
        return ""


# --- 2. CONTROLLO POSTA GMAIL (Sola lettura IMAP) ---
def decodifica_testo(header_val):
    if not header_val:
        return ""
    decoded_parts = decode_header(header_val)
    testo = ""
    for part, encoding in decoded_parts:
        if isinstance(part, bytes):
            testo += part.decode(encoding or "utf-8", errors="ignore")
        else:
            testo += part
    return testo

def controlla_gmail():
    if not GMAIL_INDIRIZZO or not GMAIL_PASSWORD_APP:
        with open("emails.json", "w", encoding="utf-8") as f:
            json.dump([], f)
        return "Controllo Gmail non configurato."

    try:
        mail = imaplib.IMAP4_SSL("imap.gmail.com")
        mail.login(GMAIL_INDIRIZZO, GMAIL_PASSWORD_APP)
        mail.select("inbox")

        status, messaggi = mail.search(None, "UNSEEN")
        id_lista = messaggi[0].split()
        if not id_lista:
            mail.logout()
            with open("emails.json", "w", encoding="utf-8") as f:
                json.dump([], f)
            return "Nessuna nuova email non letta."

        email_rilevanti = []
        email_json = []

        for num in reversed(id_lista[-15:]):
            status, dati = mail.fetch(num, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])")
            msg = email.message_from_bytes(dati[0][1])

            mittente = decodifica_testo(msg.get("From", ""))
            oggetto = decodifica_testo(msg.get("Subject", "(Nessun oggetto)"))
            data_str = msg.get("Date", "")

            mittente_low = mittente.lower()
            if any(escl in mittente_low for escl in EMAIL_ESCLUDI):
                continue

            email_rilevanti.append(f"- Da: {mittente} | Oggetto: {oggetto}")
            email_json.append({
                "mittente": mittente,
                "oggetto": oggetto,
                "data": data_str[:16]
            })
            if len(email_rilevanti) >= 6:
                break

        mail.logout()

        with open("emails.json", "w", encoding="utf-8") as f:
            json.dump(email_json, f, ensure_ascii=False, indent=2)

        if not email_rilevanti:
            return "Nessuna email importante (solo newsletter/notifiche filtrate)."
        return "\n".join(email_rilevanti)
    except Exception as e:
        return f"Errore lettura Gmail: {e}"


# --- 3. CERVELLO & APPUNTI SEMANTICI ---
def gestisci_appunti_e_domande():
    """
    Legge 'appunti.json' (se presente nel repo) per contestualizzare il briefing
    ed esegue eventuali ricerche web richieste in 'domande.json'.
    """
    contesto_extra = ""
    
    # A. Appunti salvati
    if os.path.exists("appunti.json"):
        try:
            with open("appunti.json", "r", encoding="utf-8") as f:
                appunti = json.load(f)
            if appunti:
                lista_note = [f"- {a.get('testo', a)}" if isinstance(a, dict) else f"- {a}" for a in appunti[-10:]]
                contesto_extra += "\n=== APPUNTI PERSONALI DELL'UTENTE ===\n" + "\n".join(lista_note) + "\n"
        except Exception as e:
            print(f"Errore lettura appunti.json: {e}")

    # B. Ricerche web pendenti (via Tavily)
    if os.path.exists("domande.json") and TAVILY_API_KEY:
        try:
            with open("domande.json", "r", encoding="utf-8") as f:
                domande = json.load(f)
            if domande:
                risultati_web = []
                for q in domande[:3]:
                    r = requests.post(
                        "https://api.tavily.com/search",
                        json={"api_key": TAVILY_API_KEY, "query": q, "max_results": 2},
                        timeout=10
                    ).json()
                    snippets = " ".join([res.get("content", "")[:250] for res in r.get("results", [])])
                    risultati_web.append(f"Domanda: {q}\nRisultati Web: {snippets}")
                
                contesto_extra += "\n=== RICERCHE WEB RICHIESTE ===\n" + "\n".join(risultati_web) + "\n"
                # Svuota le domande dopo averle processate
                with open("domande.json", "w", encoding="utf-8") as f:
                    json.dump([], f)
        except Exception as e:
            print(f"Errore Tavily/domande.json: {e}")

    return contesto_extra


# --- 4. NOTIZIE RSS ---
def scarica_notizie():
    storico_file = "storico_notizie.json"
    if os.path.exists(storico_file):
        with open(storico_file, "r", encoding="utf-8") as f:
            gia_viste = set(json.load(f))
    else:
        gia_viste = set()

    nuove_viste = list(gia_viste)
    argomenti = {
        "⚽ Napoli Calcio": "https://news.google.com/rss/search?q=SSC+Napoli+calcio+when:1d&hl=it&gl=IT&ceid=IT:it",
        "📰 Italia": "https://news.google.com/rss/search?q=Italia+cronaca+notizie+when:1d&hl=it&gl=IT&ceid=IT:it",
        "📱 Tecnologia": "https://news.google.com/rss/search?q=Tecnologia+innovazione+hardware+when:1d&hl=it&gl=IT&ceid=IT:it",
        "🤖 Intelligenza Artificiale": "https://news.google.com/rss/search?q=Intelligenza+Artificiale+OpenAI+Google+when:1d&hl=it&gl=IT&ceid=IT:it",
        "🚗 Auto & Motori": "https://news.google.com/rss/search?q=Auto+novita+mercato+Ferrari+BMW+Audi+when:1d&hl=it&gl=IT&ceid=IT:it"
    }

    testo_notizie = ""
    headers_rss = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    }

    # Soglia: accetta solo notizie delle ultime 24 ore
    limite_tempo = datetime.now(timezone.utc) - timedelta(hours=24)

    for categoria, url in argomenti.items():
        try:
            resp = requests.get(url, headers=headers_rss, timeout=10)
            feed = feedparser.parse(resp.content)
        except Exception as e:
            print(f"Errore download {categoria}: {e}")
            continue

        # 1. Filtra per data reale (ultime 24 ore)
        entries_recenti = []
        for entry in feed.entries:
            pub = getattr(entry, "published_parsed", None)
            if pub:
                data_pub = datetime.fromtimestamp(time.mktime(pub), tz=timezone.utc)
                if data_pub >= limite_tempo:
                    entries_recenti.append((data_pub, entry))

        # 2. Ordina dalla più recente alla più vecchia
        entries_recenti.sort(key=lambda x: x[0], reverse=True)

        testo_temp = f"\n=== CATEGORIA: {categoria} ===\n"
        notizie_trovate = 0

        for data_pub, entry in entries_recenti:
            link = getattr(entry, "link", "")
            titolo = getattr(entry, "title", "")
            if not titolo or not link or titolo in gia_viste:
                continue
            if any(ban in titolo.lower() for ban in ["oroscopo", "lotto", "superenalotto", "meteo"]):
                continue

            ora_str = data_pub.strftime("%d/%m %H:%M")
            testo_temp += f"- [{ora_str}] TITOLO: {titolo}\n  URL: {link}\n"
            nuove_viste.append(titolo)
            notizie_trovate += 1
            if notizie_trovate >= 3:
                break

        if notizie_trovate > 0:
            testo_notizie += testo_temp

    with open(storico_file, "w", encoding="utf-8") as f:
        json.dump(nuove_viste[-100:], f, ensure_ascii=False, indent=2)

    return testo_notizie


# --- 5. GENERAZIONE LLM (Gemini con fallback Groq) ---
def genera_briefing_ai(prompt):
    # Tentativo 1: Gemini
    modelli_gemini = ["gemini-4-hydrogen"]
    for modello in modelli_gemini:
        try:
            response = client.models.generate_content(
                model=modello,
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json")
            )
            testo = response.text.strip()
            if testo.startswith("```"):
                testo = testo.strip("`").replace("json\n", "", 1).strip()
            dati = json.loads(testo)
            if "frasi_hud" in dati and len(dati["frasi_hud"]) > 0:
                return dati
        except Exception as e:
            print(f"Errore Gemini {modello}: {e}")

    # Tentativo 2: Fallback Groq (come in jarvis-base)
    if GROQ_API_KEY:
        try:
            r = requests.post(
                "[https://api.groq.com/openai/v1/chat/completions](https://api.groq.com/openai/v1/chat/completions)",
                headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": {"type": "json_object"}
                },
                timeout=20
            ).json()
            testo = r["choices"][0]["message"]["content"]
            return json.loads(testo)
        except Exception as e:
            print(f"Errore fallback Groq: {e}")

    return None


# --- 6. AUDIO & NOTIFICHE ---
def genera_file_audio(testo, nome_file):
    async def genera():
        voce = "it-IT-DiegoNeural"
        comunica = edge_tts.Communicate(testo, voce)
        await comunica.save(nome_file)
    try:
        asyncio.run(genera())
        print(f"Audio Edge TTS salvato: {nome_file}")
        return True
    except Exception as e:
        print(f"Errore audio Edge TTS: {e}")
        return False

def send_notification(messaggio):
    if not NTFY_TOPIC:
        print("ATTENZIONE: Nessun topic Ntfy configurato.")
        return

    dashboard_url = "[https://alessandrocito02-rgb.github.io/Jarvis-Imola/](https://alessandrocito02-rgb.github.io/Jarvis-Imola/)"
    headers_ntfy = {
        "Title": "Jarvis - Aggiornamento Completo",
        "Priority": "high",
        "Tags": "robot,newspaper",
        "Click": dashboard_url,
        "Actions": f"view, Apri Jarvis, {dashboard_url}"
    }
    try:
        risp = requests.post(
            f"[https://ntfy.sh/](https://ntfy.sh/){NTFY_TOPIC.strip()}",
            data=messaggio.encode('utf-8'),
            headers=headers_ntfy,
            timeout=10
        )
        print(f"Notifica Ntfy inviata [{risp.status_code}]")
    except Exception as e:
        print(f"Errore Ntfy: {e}")


# --- MAIN ---
def main():
    print("1. Raccolta dati (Meteo, Gmail, Appunti, Notizie)...")
    oggi_str = datetime.now().strftime("%A %d %B %Y, ore %H:%M")
    meteo = ottieni_meteo()
    email_info = controlla_gmail()
    extra_info = gestisci_appunti_e_domande()
    notizie = scarica_notizie()

    if not notizie and not email_info:
        print("Nessun dato raccolto.")
        return

    prompt = f"""
    Sei J.A.R.V.I.S., il maggiordomo digitale personale. Oggi è il {oggi_str}.
    Analizza tutti i dati raccolti:
    === METEO LOCALE ===
    {meteo}

    === POSTA GMAIL (NON LETTE) ===
    {email_info}
    {extra_info}
    === NOTIZIE DEL GIORNO ===
    {notizie}

    ISTRUZIONI OBBLIGATORIE:
    1. Crea 6 (o 7 se ci sono ricerche web/appunti rilevanti) elementi nella lista "frasi_hud":
       - Blocco 0 (Apertura, Meteo & Posta): Saluta con "Buongiorno Signore", dai brevemente il meteo e segnala SOLO se ci sono email importanti o scadenze urgenti (ignora spam/pubblicità).
       - Blocco 1: Napoli Calcio
       - Blocco 2: Italia
       - Blocco 3: Tecnologia
       - Blocco 4: Intelligenza Artificiale
       - Blocco 5: Auto & Motori
       - Blocco 6 (opzionale, solo se presenti Appunti o Ricerche Web): Rispondi alle ricerche web o ricorda gli appunti importanti.
    2. Ogni blocco deve essere breve, fluido e discorsivo (massimo 2-3 frasi corte, circa 25-35 parole) con transizioni naturali tra un blocco e l'altro.
    3. NON usare emoji, simboli, asterischi o parentesi quadre nel campo "testo" (deve essere letto ad alta voce da un sintetizzatore vocale).
    4. Nel campo "url" inserisci il link della notizia principale del blocco (oppure "[https://mail.google.com](https://mail.google.com)" per il blocco posta/meteo).

    Restituisci ESCLUSIVAMENTE un JSON valido:
    {{
      "testo_notifica": "Riassunto schematico con emoji per notifica smartphone (includi meteo, eventuali email urgenti e titoli principali).",
      "frasi_hud": [
        {{
          "categoria": "Meteo & Posta",
          "testo": "Buongiorno Signore...",
          "url": "[https://mail.google.com](https://mail.google.com)"
        }}
      ]
    }}
    """

    print("2. Elaborazione AI...")
    dati = genera_briefing_ai(prompt)
    if not dati or "frasi_hud" not in dati:
        print("Impossibile generare il JSON.")
        return

    print("3. Generazione file audio Edge TTS...")
    os.makedirs("audio", exist_ok=True)
    # Pulisce vecchi audio in eccesso se il numero di blocchi cambia
    for old_f in os.listdir("audio"):
        if old_f.endswith(".mp3"):
            os.remove(os.path.join("audio", old_f))

    for i, item in enumerate(dati["frasi_hud"]):
        percorso_mp3 = f"audio/audio_{i}.mp3"
        genera_file_audio(item["testo"], percorso_mp3)
        item["audio"] = percorso_mp3

    with open("briefing.json", "w", encoding="utf-8") as f:
        json.dump(dati["frasi_hud"], f, ensure_ascii=False, indent=2)

    notifica_raw = dati.get("testo_notifica", "Nuovo briefing Jarvis disponibile.")
    messaggio = str(notifica_raw) if not isinstance(notifica_raw, list) else "\n".join(str(x) for x in notifica_raw)
    send_notification(messaggio)


if __name__ == "__main__":
    main()
