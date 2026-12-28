"""
config.py — Centralized configuration for RadioEdge (SDR & Edge-AI Broadcast Analytics).

All hardware, Digital Signal Processing (DSP), Automatic Speech Recognition (ASR),
and Natural Language Processing (NLP) parameters are defined here. Supports
international FM de-emphasis standards (75 us ITU Region 2 / Americas; 50 us
ITU Regions 1 & 3 / Europe, Australia, Asia-Pacific) and multilingual NLP profiles.
"""

from __future__ import annotations

import os

# =============================================================================
# PATHS & PROJECT DIRECTORIES
# =============================================================================

BASE_DIR: str = os.path.abspath(os.path.dirname(__file__))
RTL_SDR_DLL_DIR: str = os.path.join(BASE_DIR, "tools", "rtl-sdr")
DATA_DIR: str = os.path.join(BASE_DIR, "data")
SESSIONS_DIR: str = os.path.join(DATA_DIR, "sessions")

# =============================================================================
# RTL-SDR HARDWARE PARAMETERS
# =============================================================================

DEFAULT_FREQ_MHZ: float = 100.9
DEFAULT_GAIN_DB: float = 40.0
SDR_SAMPLE_RATE_HZ: int = 1_024_000   # 1.024 MS/s baseband I/Q capture rate
SDR_BLOCK_SIZE: int = 262_144         # I/Q samples per USB transfer (256 ms/block; multiple of 16,384)

# =============================================================================
# WBFM DIGITAL SIGNAL PROCESSING (DSP) PIPELINE
# =============================================================================

IQ_DECIMATION: int = 4                # Stage 1: 1.024 MHz -> 256 kHz
AUDIO_DECIMATION: int = 8             # Stage 2: 256 kHz   ->  32 kHz
AUDIO_SAMPLE_RATE_HZ: int = SDR_SAMPLE_RATE_HZ // IQ_DECIMATION // AUDIO_DECIMATION  # 32,000 Hz

# Standard FM De-emphasis time constants:
# - 75e-6 s (75 us): Americas / ITU Region 2 (Brazil, USA, Canada)
# - 50e-6 s (50 us): Europe, Australia, Asia-Pacific / ITU Regions 1 & 3
DEEMPHASIS_STANDARDS: dict[str, float] = {
    "75us (Americas / ITU-R2)": 75e-6,
    "50us (Europe & APAC / ITU-R1,R3)": 50e-6,
}
DEFAULT_DEEMPHASIS_TAU: float = 75e-6

WBFM_BANDWIDTH_HZ: float = 170_000.0  # Standard commercial WBFM channel bandwidth
BUTTERWORTH_ORDER: int = 3            # 3rd-order IIR Butterworth low-pass channel filter

# =============================================================================
# LOCK-FREE SPSC AUDIO RING BUFFER
# =============================================================================

RING_BUFFER_SAMPLES: int = AUDIO_SAMPLE_RATE_HZ * 4  # 4 s @ 32 kHz = 128,000 samples
AUDIO_CALLBACK_FRAMES: int = 2_048                   # ~64 ms per sounddevice callback

# =============================================================================
# RECORDING CHUNKING & WHISPER EDGE ASR
# =============================================================================

# 300 blocks * (262,144 / 1,024,000 s) = 300 * 0.256 s = 76.8 s per WAV chunk
BLOCKS_PER_CHUNK: int = 300
DEFAULT_WHISPER_MODEL: str = "base"   # "tiny" | "base" | "small" | "medium" | "large"
MAX_WHISPER_WORKERS: int = 2          # Concurrent background ASR worker threads
DEFAULT_LANGUAGE: str = "pt"          # ISO-639-1 code ("en", "pt", "es", etc.) or "auto"
NO_SPEECH_THRESHOLD: float = 0.6      # Whisper static/noise rejection threshold

# =============================================================================
# GRAPHICAL USER INTERFACE (PyQt6 + pyqtgraph)
# =============================================================================

SPECTRUM_TIMER_MS: int = 220          # ~4.5-8 FPS real-time PSD refresh interval
FFT_SIZE: int = 4_096                 # 4,096-point complex FFT window
SIDEBAR_WIDTH_PX: int = 390

# =============================================================================
# MULTILINGUAL ANTI-HALLUCINATION & STOPWORD PROFILES
# =============================================================================

HALLUCINATION_PHRASES: set[str] = {
    ".", "..", "...",
    # English Whisper static hallucinations
    "thank you.", "thank you", "thanks for watching.", "thanks for watching!",
    "subtitles by the amara.org community", "you", "silence",
    # Portuguese Whisper static hallucinations
    "obrigado.", "obrigado", "obrigada", "obrigada.", "silêncio", "legendas pela comunidade",
}

STOPWORDS_EN: set[str] = {
    "the", "and", "for", "that", "this", "with", "you", "are", "from", "have",
    "was", "were", "will", "would", "could", "should", "about", "into", "than",
    "then", "them", "they", "their", "there", "here", "where", "when", "what",
    "which", "who", "whom", "whose", "been", "being", "has", "had", "does",
    "did", "doing", "just", "also", "very", "more", "most", "some", "such",
    "only", "other", "another", "each", "every", "both", "either", "neither",
    "between", "through", "during", "before", "after", "above", "below", "over",
    "under", "again", "further", "once", "yeah", "okay", "like", "well", "right",
    "know", "going", "think", "really", "actually", "basically", "literally",
    "our", "your", "his", "her", "its", "can", "may", "might", "must", "shall",
}

# Comprehensive Portuguese broadcast & conversational stopwords
STOPWORDS_PT: set[str] = {
    # Articles, prepositions & contractions
    "o", "a", "os", "as", "um", "uma", "uns", "umas",
    "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas",
    "por", "para", "pra", "pro", "com", "sem", "que", "e", "ou", "mas", "se", "aos",
    "pelo", "pela", "pelos", "pelas", "sobre", "entre", "contra", "até",
    "dessa", "desse", "desta", "deste", "disso", "disto", "nesse", "nessa", "neste", "nesta",
    # Personal, possessive & indefinite pronouns
    "eu", "você", "vocês", "ele", "ela", "nós", "eles", "elas",
    "me", "te", "lhe", "vos", "lhes", "dele", "dela", "deles", "delas", "mim",
    "meu", "minha", "meus", "minhas", "teu", "tua", "teus", "tuas",
    "seu", "sua", "seus", "suas", "nosso", "nossa", "nossos", "nossas",
    "este", "esta", "esse", "essa", "aquele", "aquela",
    "isto", "isso", "aquilo", "quem", "qual", "quais",
    "todo", "toda", "todos", "todas", "tudo", "nada", "algo", "alguém", "ninguém",
    "outro", "outra", "outros", "outras", "mesmo", "mesma", "cada", "qualquer",
    "algum", "alguma", "alguns", "algumas", "tanto", "tanta", "tão",
    # Spoken broadcast fillers, adverbs & numerals
    "não", "sim", "já", "só", "também", "mais", "muito", "muita", "muitos", "muitas",
    "aqui", "ali", "lá", "como", "quando", "onde", "porque", "tá", "né", "aí",
    "então", "tipo", "assim", "gente", "sendo", "fim", "dois", "três", "apoio", "ape",
    "medida", "chegou", "acabou", "bota", "põe", "olha", "vê", "ouvir",
    "ainda", "agora", "hoje", "sempre", "nunca", "antes", "depois", "nem",
    "bem", "bom", "boa", "grande", "vez", "vezes", "coisa", "coisas", "cara", "feira",
    # High-frequency auxiliary & light verbs
    "ser", "estar", "ter", "haver", "fazer", "ir", "dar", "ver", "ficar",
    "é", "são", "foi", "foram", "era", "sou", "seja", "será",
    "vou", "vai", "vão", "vamos", "tem", "têm", "tinha", "tenho",
    "está", "estão", "estava", "sei", "sabe", "quero", "quer", "pode",
    "faz", "vem", "falar", "passar",
}

STOPWORDS_BY_LANG: dict[str, set[str]] = {
    "en": STOPWORDS_EN,
    "pt": STOPWORDS_PT,
    "auto": STOPWORDS_EN | STOPWORDS_PT,
}

# =============================================================================
# BILINGUAL BROADCAST DOMAIN ONTOLOGY (ENGLISH LABELS; EN + PT LEXICONS)
# Maps public-interest, journalistic, legislative, and cultural FM broadcasts.
# =============================================================================

BROADCAST_ONTOLOGY: dict[str, dict[str, list[str]]] = {
    "Politics & Legislative Affairs": {
        "Legislative Process": [
            # PT
            "projeto", "lei", "votação", "plenário", "comissão", "relator",
            "emenda", "veto", "pauta", "aprovação", "debate", "audiência",
            "requerimento", "decreto", "constituição",
            # EN
            "bill", "statute", "legislation", "voting", "plenary", "committee",
            "rapporteur", "amendment", "veto", "agenda", "debate", "hearing",
            "decree", "constitution",
        ],
        "Institutions & Public Office": [
            # PT
            "senado", "senador", "senadora", "câmara", "deputado", "congresso",
            "república", "presidente", "ministro", "stf", "governo",
            "parlamentar", "tribunal", "justiça", "planalto",
            # EN
            "senate", "senator", "parliament", "congress", "representative",
            "republic", "president", "minister", "supreme", "government",
            "lawmaker", "court", "justice", "federal",
        ],
    },
    "Culture & Entertainment": {
        "Music & Arts": [
            "música", "mpb", "cantor", "banda", "álbum", "sucesso", "canção",
            "artista", "cultura", "cinema", "teatro", "livro", "literatura",
            "exposição", "poesia",
            "music", "singer", "band", "album", "song", "artist", "culture",
            "cinema", "theater", "literature", "exhibition", "poetry",
        ],
        "Audience & Broadcast Identity": [
            "sorteio", "prêmio", "promoção", "participação", "rádio",
            "ouvinte", "sintonia", "ligação", "telefone",
            "radio", "listener", "station", "broadcast", "caller", "program",
        ],
    },
    "Journalism & Public Utility": {
        "News & Reporting": [
            "reportagem", "entrevista", "jornal", "notícia", "informação",
            "destaque", "urgente", "manchete", "repórter", "informe",
            "boletim", "estúdio", "locutor",
            "report", "interview", "news", "headline", "reporter", "bulletin",
            "studio", "anchor", "breaking",
        ],
        "Weather & Advisories": [
            "trânsito", "rodovia", "acidente", "engarrafamento", "clima",
            "tempo", "chuva", "temperatura", "previsão", "calor", "frio",
            "sol", "estrada", "lentidão",
            "weather", "rain", "temperature", "forecast", "storm", "highway",
        ],
        "Health & Education": [
            "saúde", "hospital", "médico", "paciente", "vacina", "doença",
            "escola", "aluno", "professor", "ensino", "universidade",
            "pesquisa", "ciência", "sus",
            "health", "hospital", "doctor", "patient", "vaccine", "disease",
            "school", "student", "teacher", "university", "research", "science",
        ],
    },
    "Economics & Finance": {
        "Markets & Fiscal Policy": [
            "economia", "dólar", "inflação", "juros", "selic", "mercado",
            "bolsa", "investimento", "imposto", "arrecadação", "orçamento",
            "pib", "crédito", "taxa",
            "economy", "dollar", "inflation", "interest", "market", "investment",
            "tax", "revenue", "budget", "gdp", "credit", "rate",
        ],
        "Labor & Social Security": [
            "emprego", "desemprego", "salário", "trabalhador", "empresa",
            "indústria", "comércio", "direitos", "aposentadoria",
            "previdência", "sindicato",
            "employment", "unemployment", "wage", "salary", "worker", "industry",
            "trade", "pension", "retirement", "union",
        ],
    },
    "Public Safety & Crime": {
        "Firearms & Tactical": [
            "fuzil", "pistola", "arma", "tiro", "calibre", "bala", "fogo",
            "armados", "munição", "carregador", "escopeta", "metralhadora",
            "oitão", "disparo", "tiroteio", "viatura", "moto", "fuga",
            "perseguição", "cerco", "veículo", "batalhão", "barreira", "blitz",
            "helicóptero", "águia", "comboio", "patrulha", "ronda", "camburão",
            "weapon", "firearm", "shooting", "patrol", "police", "pursuit",
        ],
        "Incidents & Enforcement": [
            "roubo", "furto", "assalto", "crime", "vítima", "suspeito",
            "flagrante", "comando", "homicídio", "sequestro", "latrocínio",
            "extorsão", "golpe", "fraude", "invasão", "refém", "meliante",
            "droga", "tráfico", "apreensão", "boca", "carga", "pino",
            "maconha", "cocaína", "entorpecentes", "crack", "haxixe",
            "traficante", "facção", "pcc", "cv", "operação",
            "robbery", "theft", "assault", "crime", "victim", "suspect",
            "homicide", "fraud", "trafficking", "seizure", "operation",
        ],
    },
    "Sports": {
        "Competitions": [
            "futebol", "gol", "neymar", "copa", "seleção", "campeão", "jogo",
            "time", "penta", "pelé", "bola", "convocação", "estádio",
            "torcida", "árbitro", "juiz", "pênalti", "var", "técnico",
            "campeonato", "final", "medalha", "olimpíadas",
            "soccer", "football", "goal", "cup", "champion", "match", "team",
            "stadium", "referee", "championship", "medal", "olympics",
        ],
    },
    "Religion & Faith": {
        "Worship & Discourse": [
            "deus", "jesus", "igreja", "amém", "oração", "senhor", "fé",
            "culto", "livramento", "glória", "aleluia", "pastor", "padre",
            "missa", "bíblia",
            "god", "church", "prayer", "faith", "worship", "pastor", "bible",
        ],
    },
    "Traffic & Logistics": {
        "Transit & Emergency": [
            "batida", "colisão", "capotamento", "ferido", "ambulância",
            "resgate", "bombeiros", "samu", "óbito", "atropelamento",
            "engavetamento", "socorro", "lento", "parado", "pista",
            "interditada", "semáforo", "radar", "desvio", "bloqueio",
            "pedágio", "marginal", "avenida", "congestionamento", "cruzamento",
            "ônibus", "metrô", "trem", "estação", "terminal", "caminhão",
            "carreta", "frete", "motorista", "passageiro", "frota",
            "aeroporto", "porto",
            "collision", "ambulance", "rescue", "firefighters", "traffic",
            "congestion", "bus", "subway", "train", "truck", "airport", "port",
        ],
    },
    "Society & Events": {
        "Public Gatherings": [
            "show", "festa", "evento", "festival", "ingresso", "público",
            "palco", "carnaval", "romaria", "excursão", "passeata",
            "concert", "festival", "event", "ticket", "audience", "stage", "parade",
        ],
    },
}

# English gloss dictionary for key Portuguese broadcast entities & bigrams
# (enables automatic bilingual labeling when analyzing non-English radio corpora)
PORTUGUESE_TO_ENGLISH_GLOSS: dict[str, str] = {
    "senado": "senate",
    "rádio": "radio",
    "dia": "day",
    "mundo": "world",
    "brasil": "Brazil",
    "vida": "life",
    "amor": "love",
    "música": "music",
    "brasília": "Brasilia (capital)",
    "hora": "hour/time",
    "anos": "years",
    "projeto": "legislative bill",
    "calma": "calm",
    "horas": "hours",
    "tempo": "time/weather",
    "noite": "night",
    "manhã": "morning",
    "conexão": "connection",
    "declaração": "tax return",
    "pessoas": "people",
    "notícias": "news",
    "saúde": "health",
    "programa": "program",
    "história": "history",
    "poder": "power/branch",
    "lei": "law",
    "governo": "government",
    "imposto": "tax",
    "renda": "income",
    "rádio senado": "Senate Radio (station ID)",
    "conexão senado": "Senate Connection (news show)",
    "horas minutos": "hours & minutes (timecheck)",
    "horário brasília": "Brasilia official time",
    "senado brasil": "Senate Brazil",
    "leite humano": "human milk (health campaign)",
    "imposto renda": "income tax (fiscal bulletin)",
    "escala brasileira": "Brazilian Scale (music show)",
    "anos idade": "years of age",
    "música brasileira": "Brazilian music",
    "notícias senado": "Senate news",
    "bom dia": "good morning",
}
