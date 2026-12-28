"""Generate the German SFT dataset for Home Assistant tool calling.

Every sample uses a freshly randomised house (rooms, device names, entity_ids,
states), so the model learns to map names from the device list to entity_ids
instead of memorising one house. Prompt and tool schema come from
custom_components/ha_llm_agent/llm_schema.py, the same module the integration
uses at runtime.

Each JSONL row: {"messages": [...], "meta": {"cat": ..., "gold": [...],
"answer_contains": [...]}}. "meta" is ignored by training and used by
src/eval_model.py.

This module holds the house model and the device intents; src/gen/de/assist.py
adds the Assist built-ins (music, timers, lists, weather, time, broadcasts)
through POPULATE_HOOKS, COMMANDS and CASE_HOOKS.

Usage: python src/gen_dataset.py --lang de OUT.jsonl N [SEED]
"""

from __future__ import annotations

import json
import re
import random
import string
import sys
from dataclasses import dataclass, field
from pathlib import Path

# repository: custom_components/ha_llm_agent/llm_schema.py; Hugging Face
# dataset: llm_schema.py next to gen_dataset.py
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]
                       / "custom_components" / "ha_llm_agent"))
import llm_schema as S  # noqa: E402

LANG = "de"
# answer length of the current sample (llm_schema.VERBOSITY), set in make_sample
VERBOSITY = "medium"
VERBOSITY_WEIGHTS = [("short", 2), ("medium", 4), ("long", 2), ("detailed", 2)]
R = random.Random()
# extensions (assist.py): fn(house) after populating, fn() -> extra cases
POPULATE_HOOKS: list = []
CASE_HOOKS: list = []
# fn(house, action, who) -> wording for describe() or None (assist services)
DESCRIBE_HOOKS: list = []
# set by the case loop in main(): forces one intent / question kind / turn type
FORCE: dict = {}

# --------------------------------------------------------------------------
# vocabulary
# --------------------------------------------------------------------------
# area name, preposition phrase, compound prefix, slugs
ROOMS = [
    ("Wohnzimmer", "im Wohnzimmer", "Wohnzimmer", ["wohnzimmer", "living_room", "wz"]),
    ("Küche", "in der Küche", "Küchen", ["kueche", "kitchen"]),
    ("Schlafzimmer", "im Schlafzimmer", "Schlafzimmer", ["schlafzimmer", "bedroom", "sz"]),
    ("Bad", "im Bad", "Bad", ["bad", "bathroom", "badezimmer"]),
    ("Badezimmer", "im Badezimmer", "Badezimmer", ["badezimmer", "bathroom"]),
    ("Kinderzimmer", "im Kinderzimmer", "Kinderzimmer", ["kinderzimmer", "kids_room"]),
    ("Büro", "im Büro", "Büro", ["buero", "office"]),
    ("Arbeitszimmer", "im Arbeitszimmer", "Arbeitszimmer", ["arbeitszimmer", "study"]),
    ("Flur", "im Flur", "Flur", ["flur", "hallway", "diele"]),
    ("Esszimmer", "im Esszimmer", "Esszimmer", ["esszimmer", "dining_room"]),
    ("Gästezimmer", "im Gästezimmer", "Gästezimmer", ["gaestezimmer", "guest_room"]),
    ("Keller", "im Keller", "Keller", ["keller", "basement"]),
    ("Garage", "in der Garage", "Garagen", ["garage"]),
    ("Garten", "im Garten", "Garten", ["garten", "garden"]),
    ("Terrasse", "auf der Terrasse", "Terrassen", ["terrasse", "terrace"]),
    ("Balkon", "auf dem Balkon", "Balkon", ["balkon", "balcony"]),
    ("Dachboden", "auf dem Dachboden", "Dachboden", ["dachboden", "attic"]),
    ("Waschküche", "in der Waschküche", "Waschküchen", ["waschkueche", "laundry"]),
    ("Gäste-WC", "im Gäste-WC", "WC", ["gaeste_wc", "wc"]),
    ("Ankleide", "in der Ankleide", "Ankleide", ["ankleide", "dressing_room"]),
    ("Eingang", "im Eingang", "Eingangs", ["eingang", "entrance"]),
    ("Treppenhaus", "im Treppenhaus", "Treppenhaus", ["treppenhaus", "stairs"]),
    ("Außenbereich", "im Außenbereich", "Außen", ["aussen", "outdoor"]),
    ("Abstellraum", "im Abstellraum", "Abstellraum", ["abstellraum", "storage"]),
    ("Heizungsraum", "im Heizungsraum", "Heizungsraum", ["heizungsraum", "boiler_room"]),
    ("Waschraum", "im Waschraum", "Waschraum", ["waschraum", "utility"]),
    ("Einfahrt", "in der Einfahrt", "Einfahrts", ["einfahrt", "driveway"]),
    ("Hauswirtschaftsraum", "im Hauswirtschaftsraum", "HWR", ["hwr", "utility_room"]),
    ("Werkstatt", "in der Werkstatt", "Werkstatt", ["werkstatt", "workshop"]),
    ("Carport", "im Carport", "Carport", ["carport"]),
    # v29 lost "Luftfeuchte am Rack" when the sensor sat in an area it never saw
    # ("Kammer"): less common area names, none of the acceptance house's
    ("Diele", "in der Diele", "Dielen", ["diele", "hall"]),
    ("Wohnküche", "in der Wohnküche", "Wohnküchen", ["wohnkueche", "kitchen_living"]),
    ("Salon", "im Salon", "Salon", ["salon", "parlour"]),
    ("Bügelzimmer", "im Bügelzimmer", "Bügelzimmer", ["buegelzimmer", "ironing_room"]),
    ("Hobbyraum", "im Hobbyraum", "Hobbyraum", ["hobbyraum", "hobby_room"]),
    ("Musikzimmer", "im Musikzimmer", "Musikzimmer", ["musikzimmer", "music_room"]),
    ("Spielzimmer", "im Spielzimmer", "Spielzimmer", ["spielzimmer", "playroom"]),
    ("Fitnessraum", "im Fitnessraum", "Fitnessraum", ["fitnessraum", "gym"]),
    ("Partykeller", "im Partykeller", "Partykeller", ["partykeller", "party_room"]),
    ("Vorratsraum", "im Vorratsraum", "Vorratsraum", ["vorratsraum", "pantry"]),
    ("Nähzimmer", "im Nähzimmer", "Nähzimmer", ["naehzimmer", "sewing_room"]),
    ("Lesezimmer", "im Lesezimmer", "Lesezimmer", ["lesezimmer", "reading_room"]),
    ("Gästebad", "im Gästebad", "Gästebad", ["gaestebad", "guest_bath"]),
    ("Serverraum", "im Serverraum", "Serverraum", ["serverraum", "server_room"]),
    ("Jugendzimmer", "im Jugendzimmer", "Jugendzimmer", ["jugendzimmer", "teen_room"]),
    ("Babyzimmer", "im Babyzimmer", "Babyzimmer", ["babyzimmer", "nursery"]),
    ("Galerie", "auf der Galerie", "Galerie", ["galerie", "gallery"]),
    ("Empore", "auf der Empore", "Empore", ["empore", "loft"]),
    ("Kellerflur", "im Kellerflur", "Kellerflur", ["kellerflur", "basement_hall"]),
    ("Saunabereich", "im Saunabereich", "Sauna", ["sauna", "sauna_area"]),
    ("Gartenzimmer", "im Gartenzimmer", "Gartenzimmer", ["gartenzimmer", "garden_room"]),
    ("Lenas Zimmer", "in Lenas Zimmer", "", ["lena", "lenas_zimmer"]),
    ("Zimmer Paul", "im Zimmer von Paul", "", ["paul", "zimmer_paul"]),
    ("Mias Zimmer", "in Mias Zimmer", "", ["mia", "mias_zimmer"]),
    ("Studio", "im Studio", "Studio", ["studio"]),
    ("Hof", "im Hof", "Hof", ["hof", "yard"]),
    ("Innenhof", "im Innenhof", "Innenhof", ["innenhof", "courtyard"]),
    ("Dachterrasse", "auf der Dachterrasse", "Dachterrassen", ["dachterrasse", "roof_terrace"]),
    ("Hinterhof", "im Hinterhof", "Hinterhof", ["hinterhof", "backyard"]),
]
N_BASE_ROOMS = 30
ROOM_BY_NAME = {r[0]: r for r in ROOMS}
OUTDOOR = ("Garten", "Terrasse", "Balkon", "Außenbereich", "Einfahrt", "Carport",
           "Hof", "Innenhof", "Dachterrasse", "Hinterhof")
UTILITY = ("Abstellraum", "Heizungsraum", "Waschraum", "Hauswirtschaftsraum",
           "Werkstatt", "Keller", "Dachboden", "Garage", "Waschküche")
INDOOR = [r[0] for r in ROOMS if r[0] not in OUTDOOR + ("Garage",)]
NO_GROUP_COVERS = ("Markise", "Garagentor")
# rooms that often have a window and a balcony or patio door with covers
TWO_COVER_ROOMS = ("Wohnzimmer", "Esszimmer", "Küche", "Schlafzimmer", "Arbeitszimmer",
                   "Kinderzimmer", "Büro")

# device type: (label, gender m/f/n/pl, slugs, compound-able)
TYPES = {
    "light": [
        ("Deckenlicht", "n", ["decke", "deckenlicht", "ceiling"], False),
        ("Licht", "n", ["licht", "light"], True),
        ("Deckenlampe", "f", ["deckenlampe", "ceiling_lamp"], False),
        ("Lampe", "f", ["lampe", "lamp"], True),
        ("Stehlampe", "f", ["stehlampe", "floor_lamp"], False),
        ("Leselampe", "f", ["leselampe", "reading_lamp"], False),
        ("LED-Streifen", "m", ["led_strip", "ledstreifen"], False),
        ("Spots", "pl", ["spots", "spotlights"], False),
        ("Wandlampe", "f", ["wandlampe", "wall_lamp"], False),
        ("Lichterkette", "f", ["lichterkette", "fairy_lights"], False),
        ("Pendelleuchte", "f", ["pendelleuchte", "pendant"], False),
        ("Nachttischlampe", "f", ["nachttischlampe", "bedside"], False),
        ("Spiegellicht", "n", ["spiegel", "mirror_light"], False),
    ],
    "switch": [
        ("Steckdose", "f", ["steckdose", "plug", "socket"], False),
        ("Kaffeemaschine", "f", ["kaffeemaschine", "coffee"], False),
        ("Heizlüfter", "m", ["heizluefter", "heater"], False),
        ("Luftentfeuchter", "m", ["entfeuchter", "dehumidifier"], False),
        ("Teichpumpe", "f", ["teichpumpe", "pond_pump"], False),
        ("Bewässerung", "f", ["bewaesserung", "irrigation"], False),
        ("Weihnachtsbaum", "m", ["weihnachtsbaum", "xmas_tree"], False),
        ("Drucker", "m", ["drucker", "printer"], False),
        ("Wasserkocher", "m", ["wasserkocher", "kettle"], False),
        ("Monitor", "m", ["monitor", "screen"], False),
    ],
    "cover": [
        ("Rollladen", "m", ["rollladen", "shutter"], True),
        ("Rollläden", "pl", ["rolllaeden", "shutters"], False),
        ("Jalousie", "f", ["jalousie", "blinds"], False),
        ("Rollo", "n", ["rollo", "blind"], False),
        ("Markise", "f", ["markise", "awning"], False),
    ],
    "climate": [
        ("Heizung", "f", ["heizung", "heating", "thermostat"], True),
        ("Thermostat", "n", ["thermostat", "trv"], False),
        ("Klimaanlage", "f", ["klima", "aircon"], False),
        ("Fußbodenheizung", "f", ["fussbodenheizung", "floor_heating"], False),
        ("Heizkörper", "m", ["heizkoerper", "radiator"], False),
    ],
    "fan": [
        ("Ventilator", "m", ["ventilator", "fan"], False),
        ("Deckenventilator", "m", ["deckenventilator", "ceiling_fan"], False),
        ("Lüftung", "f", ["lueftung", "ventilation"], False),
    ],
    "media_player": [
        ("Fernseher", "m", ["tv", "fernseher"], False),
        ("Lautsprecher", "m", ["speaker", "sonos", "lautsprecher"], False),
        ("Soundbar", "f", ["soundbar"], False),
        ("Radio", "n", ["radio"], False),
    ],
}

LOCKS = [("Haustür", "f", ["haustuer", "front_door"]),
         ("Kellertür", "f", ["kellertuer", "basement_door"]),
         ("Terrassentür", "f", ["terrassentuer", "patio_door"]),
         ("Gartentor", "n", ["gartentor", "garden_gate"]),
         ("Hintertür", "f", ["hintertuer", "back_door"])]
VACUUMS = [("Saugroboter", "m", ["saugroboter", "roborock", "robot"]),
           ("Staubsauger", "m", ["staubsauger", "vacuum"])]
SCENES = ["Filmabend", "Gute Nacht", "Kochen", "Entspannen", "Party", "Lesen",
          "Aufwachen", "Abendessen", "Romantisch", "Hell", "Konzentration"]
SCRIPTS = ["Alles aus", "Urlaubsmodus", "Gute-Nacht-Routine", "Kaffee kochen",
           "Haus verlassen", "Ankommen"]
BUTTONS = [("Garagentor", "n", ["garagentor_taster", "garage_door_button"]),
           ("Klingel", "f", ["klingel", "doorbell_button"])]

COLORS = {"rot": "red", "grün": "green", "blau": "blue", "gelb": "yellow",
          "orange": "orange", "lila": "purple", "pink": "pink", "weiß": "white",
          "türkis": "turquoise", "violett": "violet"}
COLOR_TEMPS = {"warmweiß": 2700, "kaltweiß": 6000, "neutralweiß": 4000}

# brand-named devices: user says the generic noun, the name is the product
BRAND_MEDIA = [("LG webOS Smart TV", "Fernseher", "m"), ("Samsung TV", "Fernseher", "m"),
               ("Sony Bravia", "Fernseher", "m"), ("Philips Ambilight", "Fernseher", "m"),
               ("Sonos One", "Lautsprecher", "m"), ("Echo Dot", "Lautsprecher", "m"),
               ("HomePod", "Lautsprecher", "m"), ("Bose Soundbar", "Soundbar", "f")]
# voice satellites expose a media_player that is no TV
def voice_media_name():
    hx = "".join(R.choice("0123456789abcdef") for _ in range(6))
    return R.choice([f"Home Assistant Voice {hx} Media Player", f"Home Assistant Voice {hx[:6]}",
                     f"ESPHome Voice {hx[:4]} Media Player", "Echo Show", "Nest Mini",
                     f"Echo Dot {hx[:4]}", f"Echo Show {hx[:4]} Media Player",
                     f"Atom Echo {hx[:6]} Media Player"])


HUMIDITY_SPOTS = [("Serverschrank", "am Serverschrank"), ("Aquarium", "am Aquarium"),
                  ("Terrarium", "im Terrarium"), ("Humidor", "im Humidor"),
                  ("Gewächshaus", "im Gewächshaus"), ("Weinregal", "am Weinregal"),
                  ("Werkbank", "an der Werkbank"), ("Kleiderschrank", "im Kleiderschrank"),
                  ("Filamentbox", "in der Filamentbox"), ("Klavier", "am Klavier"),
                  ("Bücherregal", "am Bücherregal"), ("Wickeltisch", "am Wickeltisch"),
                  ("Netzwerkschrank", "am Netzwerkschrank"), ("Vitrine", "in der Vitrine"),
                  ("Babybett", "am Babybett"), ("Gitarrenkoffer", "im Gitarrenkoffer"),
                  ("Pflanzenregal", "am Pflanzenregal"), ("Brutkasten", "im Brutkasten"),
                  ("Tresor", "im Tresor"), ("Holzlager", "am Holzlager"),
                  ("Kellerregal", "am Kellerregal"), ("Schreibtisch", "am Schreibtisch"),
                  ("Server", "am Server"), ("NAS", "am NAS"), ("Homelab", "im Homelab"),
                  ("Schaltschrank", "am Schaltschrank"), ("Zählerschrank", "am Zählerschrank"),
                  ("Bett", "am Bett"), ("Sofa", "am Sofa"), ("Fensterbank", "an der Fensterbank"),
                  ("Kamin", "am Kamin"), ("Heizkessel", "am Heizkessel"),
                  ("Kühlregal", "am Kühlregal"), ("Bonsai", "am Bonsai"),
                  ("Orchideen", "bei den Orchideen"), ("Schuhschrank", "im Schuhschrank"),
                  ("Bettkasten", "im Bettkasten"), ("Werkzeugschrank", "im Werkzeugschrank")]
# v27 still read "Luftfeuchte am Rack" from another sensor: it knew the ~40
# spot words above by heart but did not match an unknown one to its name.
# Many more words, short loanwords among them, and made-up words that can
# only be matched by copying ("Rack" itself stays out as a test).
SPOT_WORDS_M = ["Schrank", "Tresen", "Kühlschrank", "Weinkühlschrank",
                "Drucker", "3D-Drucker", "Router", "Switch", "Pi", "Raspberry", "Server 2",
                "Tank", "Silo", "Pool", "Teich", "Hängeschrank", "Spind", "Koffer", "Container", "Bunker", "Stall", "Hühnerstall",
                "Kaninchenstall", "Käfig", "Pizzaofen", "Grill", "Smoker", "Schreibtisch 2",
                "Getränkeschrank", "Medizinschrank", "Archivschrank", "Aktenschrank", "Plattenspieler",
                "Flügel", "Kontrabass", "Hochbeet", "Frühbeet", "Kräuterbeet", "Dörrautomat",
                "Gefrierschrank", "Fermenter", "Gärschrank", "Reifeschrank",
                "Brotkasten", "Hamsterkäfig", "Vogelkäfig", "Vorratsschrank", "Wäscheständer",
                "Desk", "Stack", "Cluster", "Mini-PC", "NUC", "Rechner", "PC", "Tower", "Modem"]
SPOT_WORDS_F = ["Box", "Kiste", "Truhe", "Hütte", "Laube", "Vitrine 2", "Kommode", "Anrichte", "Zisterne", "Tonne", "Regentonne", "Kühlbox", "Gefriertruhe",
                "Zigarrenkiste", "Weinkiste", "Wurmkiste", "Schublade", "Hängematte", "Orgel",
                "Harfe", "Gitarre", "Geige", "Theke", "Bar", "Konsole",
                "Lüftungsanlage", "Wärmepumpe", "Batterie", "Hausbatterie", "Solaranlage"]
SPOT_WORDS_N = ["Regal", "Terrarium 2", "Fass", "Weinfass", "Depot", "Gästebett", "Hochbett", "Kinderbett", "Sideboard",
                "Gewürzregal", "Schuhregal", "Holzregal", "Paludarium", "Vivarium", "Insektarium",
                "Formicarium", "Klavier 2", "Schlagzeug", "Cello", "Mischpult", "Notebook",
                "Patchpanel", "Serverregal", "Gartenhaus", "Baumhaus", "Spielhaus", "Zelt"]
PSEUDO_SYL = ["ka", "lo", "ri", "tra", "ben", "mo", "zu", "fel", "dor", "ix", "an", "vo",
              "ske", "plu", "ger", "nim", "ta", "ro", "wen", "sa", "bri", "kon", "el", "us"]


def spot_word():
    """(word, prepositional phrase) for a spot sensor: a known spot, a new
    word or a made-up one ("Kalotra", "am Kalotra")."""
    r = R.random()
    if r < 0.35:
        return R.choice(HUMIDITY_SPOTS)
    if r < 0.7:
        g = R.choice("mmfn")
        w = R.choice({"m": SPOT_WORDS_M, "f": SPOT_WORDS_F, "n": SPOT_WORDS_N}[g])
    else:
        g = R.choice("mn")
        w = "".join(R.choice(PSEUDO_SYL) for _ in range(R.choice([2, 2, 3]))).capitalize()
        if R.random() < 0.25:
            w = w.upper()[:R.choice([2, 3, 4])]
    if g == "f":
        return w, R.choice([f"in der {w}", f"an der {w}", f"bei der {w}"])
    return w, R.choice([f"am {w}", f"am {w}", f"im {w}", f"beim {w}"])


BRAND_VACUUM = ["S8 MaxV Ultra", "Roborock S7", "Dreame L10s", "Roomba i7",
                "Deebot X1", "Valetudo"]
MOWERS = ["Automower", "Mählanie", "Rasenroboter", "Gardena Sileno", "Worx Landroid"]
PLANTS = ["Tomaten", "Chili", "Basilikum", "Petersilie", "Erdbeeren", "Monstera",
          "Ficus", "Gurken", "Zitronenbaum", "Lavendel", "Thymian", "Salbei", "Schnittlauch",
          "Kaktus", "Aloe Vera", "Bonsai", "Efeu", "Himbeeren", "Zucchini", "Salat",
          "Oregano", "Feigenbaum", "Gummibaum", "Orchidee", "Olivenbaum"]
JUNK_SWITCHES = ["Gosund Sp1 03 Relay", "ACE 2 Drying", "Max-PC", "Sonoff Basic 4",
                 "Shelly Plug S 2", "Enable guest Wi-Fi", "Tasmota Relay 1",
                 "Warmwasser Boost", "Hauswasserwerk", "Aquarium Pumpe"]
# appliances: a status sensor and a power switch with nearly the same name
# ("Trockner" + "Trockner Power"): commands go to the switch, questions to the
# sensor
APPLIANCES = [("Trockner", "m", "trockner"), ("Waschmaschine", "f", "waschmaschine"),
              ("Spülmaschine", "f", "spuelmaschine"),
              ("Geschirrspüler", "m", "geschirrspueler"),
              ("3D-Drucker", "m", "drucker_3d"), ("Wäschetrockner", "m", "dryer")]
# raw states as integrations report them (Home Connect, Miele, SmartThings, ...)
APP_RAW = {"running": ["running", "In Betrieb", "Läuft", "drying", "in_use", "run"],
           "finished": ["finished", "Programm beendet", "Ende", "end", "program_ended"],
           "off": ["off", "Aus"], "idle": ["idle", "Bereit", "standby", "programmed",
                                          "waiting_to_start"],
           "paused": ["pause", "paused", "Pausiert"],
           "offline": ["not_connected", "disconnected", "Offline"]}
APP_ANSWER = {"running": ("läuft noch", "läuft"), "finished": ("ist fertig", "fertig"),
              "off": ("ist aus", "aus"), "idle": ("ist bereit, läuft aber gerade nicht",
                                                  "läuft aber gerade nicht"),
              "paused": ("ist pausiert", "pausiert"),
              "offline": ("ist gerade nicht verbunden", "nicht verbunden")}
VACUUM_BUTTONS = [("Vollreinigung", "die Vollreinigung"), ("Absaugen", "das Absaugen"),
                  ("Mopp waschen", "das Mopp-Waschen")]
TOGGLES = ["Urlaub", "Gästemodus", "Partymodus", "Schlafmodus", "Putzmodus"]

UNKNOWN_DEVICES = [("Sauna", "f"), ("Whirlpool", "m"), ("Pool-Pumpe", "f"),
                   ("Kamin", "m"), ("Aquarium", "n"), ("Rasenmäher", "m"),
                   ("Springbrunnen", "m"), ("Wäschetrockner", "m"),
                   ("Geschirrspüler", "m"), ("Backofen", "m"), ("Klimagerät", "n"),
                   ("Garagentor", "n"), ("Torbeleuchtung", "f")]

ART_ACC = {"m": "den", "f": "die", "n": "das", "pl": "die"}
ART_NOM = {"m": "der", "f": "die", "n": "das", "pl": "die"}
ART_DAT = {"m": "dem", "f": "der", "n": "dem", "pl": "den"}
ALL_ACC = {"m": "alle", "f": "alle", "n": "alle", "pl": "alle"}


def de_num(x: float) -> str:
    if float(x).is_integer():
        return str(int(x))
    return f"{x:.1f}".replace(".", ",")


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


# --------------------------------------------------------------------------
# house model
# --------------------------------------------------------------------------
@dataclass
class Ent:
    eid: str
    name: str
    area: str | None
    domain: str
    label: str = ""          # device type label, e.g. "Deckenlicht"
    gender: str = "n"
    state: str = "off"
    attrs: dict = field(default_factory=dict)
    hidden: str = ""         # type label that the name no longer shows
    voice: bool = False      # media player of a voice satellite
    obj: str = ""            # "am Spiegelschrank": fixture or floor in the name

    @property
    def plural(self) -> bool:
        return self.gender == "pl"


class House:
    def __init__(self, size: int):
        self.ents: list[Ent] = []
        self.used_ids: set[str] = set()
        self.used_names: set[str] = set()
        self.sat_player = None                # speaker of the voice device
        self.sat_loc = None                   # ... and the area of the device
        self.cryptic = R.random() < 0.3       # some houses use vendor ids
        # some houses: all devices of a domain share a long vendor prefix and
        # differ only in the last hex digits (Homematic, Zigbee, Shelly)
        self.shared = {}
        for dom in ("climate", "light", "cover", "switch", "binary_sensor"):
            if R.random() < 0.18:
                self.shared[dom] = R.choice([
                    "hmip_etrv_b_2_r4m_00a3c5e7f91", "hmip_swdm_2_00b4d6f8a2c3e",
                    "shellydimmer2_3c8a1fe0", "0x00158d000", "zigbee2mqtt_0x84fd27fffe",
                    "lumi_lumi_sensor_magnet_aq2_00158d", "tz3000_ji4araar_ts0001_"])
        self.english_ids = R.random() < 0.4
        base = [r[0] for r in ROOMS[:N_BASE_ROOMS] if r[0] != "Badezimmer"]
        n_rooms = max(2, min(len(base) - 3, size // 4 + R.randint(-1, 2)))
        names = R.sample(base, n_rooms)
        # 0-3 less common areas in place of ordinary ones
        rare = [r[0] for r in ROOMS[N_BASE_ROOMS:]]
        for _ in range(R.choice([0, 1, 1, 2, 3])):
            spare = [i for i, n in enumerate(names)
                     if n not in ("Wohnzimmer", "Küche", "Schlafzimmer", "Bad")]
            new = [n for n in rare if n not in names]
            if spare and new:
                names[R.choice(spare)] = R.choice(new)
        if "Bad" in names and R.random() < 0.4:
            names[names.index("Bad")] = "Badezimmer"
        self.rooms = names
        self.appliances: list[tuple[str, str, Ent, Ent]] = []
        self._populate(size)
        for hook in POPULATE_HOOKS:
            hook(self)

    # ---- id / name helpers ----
    def _slug(self, room: str | None, type_slugs: list[str], domain: str) -> str:
        rslugs = ROOM_BY_NAME[room][3] if room else ["haus", "home"]
        if domain in self.shared and R.random() < 0.9:
            tail = "".join(R.choices("0123456789abcdef", k=R.choice([2, 3])))
            base = self.shared[domain] + tail
        elif self.cryptic and R.random() < 0.6:
            vendor = R.choice(["shelly1", "shellyplus1pm", "hue_color_lamp",
                               "tz3000", "sonoff_basic", "zbmini", "tasmota",
                               "fritz_dect", "homematic_hm", "tuya"])
            tail = "".join(R.choices("0123456789abcdef", k=R.choice([4, 6])))
            base = f"{vendor}_{tail}"
        else:
            rs = rslugs[1] if self.english_ids and len(rslugs) > 1 else rslugs[0]
            ts = type_slugs[1] if self.english_ids and len(type_slugs) > 1 else type_slugs[0]
            base = R.choice([f"{rs}_{ts}", f"{ts}_{rs}", f"{rs}_{ts}"])
        eid = f"{domain}.{base}"
        i = 2
        while eid in self.used_ids:
            eid = f"{domain}.{base}_{i}"
            i += 1
        self.used_ids.add(eid)
        return eid

    def _name(self, room: str | None, label: str, compound: bool) -> str:
        opts = []
        if room:
            opts += [f"{room} {label}", f"{label} {room}"]
            if compound and ROOM_BY_NAME[room][2]:
                opts += [ROOM_BY_NAME[room][2] + label.lower()]
        else:
            opts += [label]
        name = R.choice(opts)
        i = 2
        base = name
        while name in self.used_names:
            name = f"{base} {i}"
            i += 1
        self.used_names.add(name)
        return name

    def add(self, domain, room, label, gender, slugs, compound=False,
            name=None, state="off", attrs=None):
        eid = self._slug(room, slugs, domain)
        if name is None:
            name = self._name(room, label, compound)
        else:
            self.used_names.add(name)
        e = Ent(eid, name, room, domain, label, gender, state, attrs or {})
        self.ents.append(e)
        return e

    def add_voice_media(self, room):
        name = voice_media_name()
        if name in self.used_names:
            return None
        e = self.add("media_player", room, "Lautsprecher", "m",
                     [name.lower().replace(" ", "_"), "voice_media_player"], name=name,
                     state=R.choice(["idle", "idle", "off"]),
                     attrs={"volume_level": R.choice([0.3, 0.5, 0.7])})
        e.voice = True
        return e

    def add_spot_humidity(self, room):
        spot, prep = spot_word()
        if [e for e in self.ents if e.attrs.get("_spot") == prep]:
            return None
        slug = re.sub(r"[^a-z0-9]+", "_", spot.lower().replace("ä", "ae").replace("ö", "oe")
                      .replace("ü", "ue").replace("ß", "ss")).strip("_")
        return self.add("sensor", room, "Luftfeuchtigkeit", "f", ["humidity", slug],
                        name=R.choice([f"{spot} Luftfeuchte", f"Luftfeuchtigkeit {spot}",
                                       f"{spot} Humidity", f"{spot} Feuchte"]),
                        state=str(R.randint(30, 75)),
                        attrs={"device_class": "humidity", "unit_of_measurement": "%",
                               "_spot": prep})

    def add_device_humidity(self):
        """A device that measures humidity by itself and is named after the
        device, not a spot: "CFS Humidity" (filament box of a 3D printer),
        "4C21 9A0B Humidity". v30 answered "Luftfeuchte am Rack" with such a
        sensor from another room."""
        r = R.random()
        if r < 0.4:
            name = R.choice(["CFS", "ACE 2", "AMS", "AMS Lite", "Dryer Box", "Sunlu S4",
                             "Eibos", "Polybox", "Luftentfeuchter", "Comedes", "Meaco",
                             "Trotec TTK", "Ecoflow Wave", "Klimagerät", "Inkubator"])
            slug = re.sub(r"[^a-z0-9]+", "_", name.lower().replace("ä", "ae")
                          .replace("ö", "oe").replace("ü", "ue")).strip("_")
        else:
            hx = "".join(R.choice("0123456789ABCDEF") for _ in range(8))
            name = f"{hx[:4]} {hx[4:]}" if r < 0.7 else f"TH {hx[:4]}"
            slug = name.lower().replace(" ", "_")
        name = R.choice([f"{name} Humidity", f"{name} Humidity", f"{name} Luftfeuchtigkeit"])
        eid = f"sensor.{slug}_humidity"
        if eid in self.used_ids or name in self.used_names:
            return None
        room = R.choice(self.rooms) if R.random() < 0.8 else None
        e = Ent(eid, name, room, "sensor", "Luftfeuchtigkeit", "f", str(R.randint(15, 60)),
                {"device_class": "humidity", "unit_of_measurement": "%", "_device": True})
        self.used_ids.add(eid)
        self.used_names.add(name)
        self.ents.append(e)
        return e

    def add_room_group(self, room):
        """A group of a room's covers ("Rollläden Wohnzimmer", "Rollos Wohn-
        und Esszimmer") next to its members, as many installs have it."""
        if self.room_group("cover", room) or len(self.of("cover", room, plain=True)) < 2:
            return None
        word = R.choice(["Rollläden", "Rollos", "Rolladen", "Jalousien"])
        names = [f"{word} {room}", f"{room} {word}", f"Alle {word} {room}"]
        if room.endswith("zimmer"):
            others = [r for r in TWO_COVER_ROOMS if r.endswith("zimmer") and r != room]
            if others:
                names.append(f"{word} {room[:-6]}- und {R.choice(others)}")
        name = R.choice(names)
        if name in self.used_names:
            return None
        st = R.choice(["open", "closed"])
        return self.add("cover", room, "__roomgroup__", "pl",
                        [R.choice(["rolladen", "rollos", "jalousien"]), "covers"],
                        name=name, state=st,
                        attrs={"current_position": 100 if st == "open" else 0})

    def add_weather_station(self):
        """One weather station, two humidity sensors with a shared id prefix:
        sensor.gw2000a_humidity outside, sensor.gw2000a_indoor_humidity at a
        spot inside. v25/v26 answered "Luftfeuchte am Rack" (Rack Luftfeuchte,
        gw2000a_indoor_humidity) with the shorter id of the loggia sensor."""
        dev = R.choice(["gw2000a", "gw1100a", "gw2000b", "ws3900", "hp2560", "wh2650",
                        "ecowitt", "netatmo", "ws90", "gw3000"])
        if any(e.eid.startswith(f"sensor.{dev}_") for e in self.ents):
            return None
        indoor = [r for r in self.rooms if r not in OUTDOOR]
        if not indoor:
            return None
        outdoor = [r for r in self.rooms if r in OUTDOOR]
        if outdoor and R.random() < 0.7:
            oroom = R.choice(outdoor)
            oname, oprep = oroom, ROOM_BY_NAME[oroom][1]
        else:
            oroom = None
            oname, oprep = R.choice([("Außen", "draußen"), ("Draußen", "draußen"),
                                     ("Wetterstation", "an der Wetterstation"),
                                     ("Garten", "im Garten"), ("Dach", "auf dem Dach")])
        iroom = R.choice(indoor)
        spot, iprep = spot_word() if R.random() < 0.8 else (iroom, ROOM_BY_NAME[iroom][1])
        if spot == iroom and [x for x in self.of("sensor", iroom)
                              if x.attrs.get("device_class") == "humidity"]:
            return None       # two humidity sensors would answer "im Wohnzimmer"
        if [e for e in self.ents if e.attrs.get("_spot") in (oprep, iprep)] or \
                {f"{oname} Luftfeuchte", f"{spot} Luftfeuchte"} & self.used_names:
            return None
        made = []
        for eid, room, name, prep, kind, val in (
                (f"{dev}_humidity", oroom, f"{oname} Luftfeuchte", oprep, "humidity",
                 R.randint(40, 98)),
                (f"{dev}_indoor_humidity", iroom, f"{spot} Luftfeuchte", iprep, "humidity",
                 R.randint(30, 70)),
                (f"{dev}_outdoor_temperature", oroom, f"{oname} Temperatur", None,
                 "temperature", round(R.uniform(-5, 30), 1)),
                (f"{dev}_indoor_temperature", iroom, f"{spot} Temperatur", None,
                 "temperature", round(R.uniform(17, 30), 1))):
            unit = "%" if kind == "humidity" else "°C"
            e = Ent(f"sensor.{eid}", name, room, "sensor",
                    "Luftfeuchtigkeit" if kind == "humidity" else "Temperatur", "f", str(val),
                    {"device_class": kind, "unit_of_measurement": unit,
                     **({"_spot": prep, "_station": True} if prep else {})})
            if kind == "temperature" and R.random() < 0.5:
                continue
            self.used_ids.add(e.eid)
            self.used_names.add(name)
            self.ents.append(e)
            made.append(e)
        return made

    def _populate(self, size: int):
        for room in self.rooms:
            outdoor = room in OUTDOOR
            # lights: 0-3 per room; outdoor/utility rooms often have none
            n_lights = R.choice([0, 0, 1, 1, 2] if room in OUTDOOR + UTILITY
                                else [0, 1, 1, 1, 2, 2, 3])
            room_lights = []
            for lt in R.sample(TYPES["light"], n_lights):
                on = R.random() < 0.4
                room_lights.append(self.add(
                    "light", room, lt[0], lt[1], lt[2], lt[3],
                    state="on" if on else "off",
                    attrs={"brightness": R.randint(20, 255)} if on else {}))
            # real installs often name the main light just like the room
            if room_lights and R.random() < 0.25 and room not in self.used_names:
                # the name no longer says what kind of light it is, so no
                # sample may call it "die Deckenlampe in der Küche"
                room_lights[0].name = room
                room_lights[0].hidden, room_lights[0].label = room_lights[0].label, ""
                self.used_names.add(room)
                if len(room_lights) > 1 and R.random() < 0.6:
                    sides = R.choice([["Links", "Rechts", "Mitte"], ["Decke", "Wand", "Ecke"],
                                      ["Insel", "Spots", "Theke"], ["1", "2", "3"]])
                    for lt, side in zip(room_lights[1:], sides):
                        if f"{room} {side}" not in self.used_names:
                            self.used_names.discard(lt.name)
                            lt.name = f"{room} {side}"
                            lt.hidden, lt.label = lt.label, ""
                            self.used_names.add(lt.name)
            # many lamps carry a name without their room ("Sternenhimmel",
            # "Licht Sideboard"); only the area column ties them to the room
            for lt in room_lights:
                if lt.name != room and R.random() < 0.3:
                    free = [n for n in FREE_LIGHT_NAMES if n not in self.used_names]
                    if free:
                        self.used_names.discard(lt.name)
                        lt.name = R.choice(free)
                        lt.hidden, lt.label = lt.label or lt.hidden, ""
                        self.used_names.add(lt.name)
            # a lamp named after its fixture: "Spiegelschrank", "Licht Treppe",
            # "Badezimmer Spiegelschrank"
            plain = [lt for lt in room_lights if lt.label]
            if plain and R.random() < 0.35:
                lt = R.choice(plain)
                objs = [o for o in OBJ_LIGHTS if o[0] not in self.rooms
                        and not any(o[0] in n for n in self.used_names)]
                if objs:
                    obj, phrase = R.choice(objs)
                    self.used_names.discard(lt.name)
                    lt.name = R.choice([obj, f"Licht {obj}", f"{obj} Licht", f"{obj} Lampe",
                                        f"{room} {obj}"])
                    lt.hidden, lt.label, lt.obj = lt.label, "", phrase
                    self.used_names.add(lt.name)
            if not outdoor and room not in ("Flur", "Treppenhaus", "Gäste-WC") \
                    and room not in UTILITY and R.random() < 0.55:
                ct = R.choice(TYPES["cover"][:4])
                pos = R.choice([0, 0, 100, 100, 50, 30])
                if room in TWO_COVER_ROOMS and R.random() < 0.35:
                    # window and balcony door: "die Rollläden im Esszimmer"
                    # means both
                    word = R.choice(["Rollladen", "Rolladen", "Rollo", "Jalousie"])
                    gender = {"Rollo": "n", "Jalousie": "f"}.get(word, "m")
                    door = R.choice(["Balkontür", "Balkontüre", "Terrassentür", "Tür"])
                    for part, slug in (("Fenster", "fenster"), (door, "balkontuer")):
                        name = R.choice([f"{word} {part} {room}", f"{room} {word} {part}"])
                        if name in self.used_names:
                            continue
                        p2 = R.choice([pos, pos, 0, 100])
                        self.add("cover", room, word, gender,
                                 [f"{ct[2][0]}_{slug}", f"{ct[2][1]}_{slug}"], name=name,
                                 state="closed" if p2 == 0 else "open",
                                 attrs={"current_position": p2})
                else:
                    self.add("cover", room, ct[0], ct[1], ct[2], ct[3],
                             state="closed" if pos == 0 else "open",
                             attrs={"current_position": pos})
            if room in ("Terrasse", "Balkon", "Außenbereich") and R.random() < 0.5:
                self.add("cover", room, "Markise", "f", ["markise", "awning"],
                         state=(st := R.choice(["open", "closed"])),
                         attrs={"current_position": 100 if st == "open" else 0})
            if not outdoor and room not in UTILITY and R.random() < 0.5:
                # floor heating only in bathrooms
                ct = R.choice([t for t in TYPES["climate"]
                               if room in ("Bad", "Badezimmer") or t[0] != "Fußbodenheizung"])
                target = R.choice([18, 19, 20, 20.5, 21, 21.5, 22, 23])
                cur = round(target + R.uniform(-2, 1.5), 1)
                self.add("climate", room, ct[0], ct[1], ct[2], ct[3],
                         state=R.choice(["heat", "heat", "off", "auto"]),
                         attrs={"current_temperature": cur, "temperature": target,
                                "hvac_action": R.choice(["heating", "idle"])})
                # radiator and split unit in one room: "die Heizung" is the
                # radiator, "die Klimaanlage" the split unit (v18 set the
                # split unit for "den Heizkörper")
                if ct[0] != "Klimaanlage" and R.random() < 0.3:
                    self.add("climate", room, "Klimaanlage", "f", ["klima", "split_unit"],
                             name=R.choice([None, f"Split {room}", f"{room} Splitgerät", f"Splitgerät {room}"]),
                             state=R.choice(["off", "off", "cool", "heat_cool"]),
                             attrs={"current_temperature": cur,
                                    "temperature": R.choice([21, 22, 23, 24])})
            if not outdoor and R.random() < 0.45:
                t = round(R.uniform(17, 24.5), 1)
                self.add("sensor", room, "Temperatur", "f",
                         ["temperatur", "temperature"],
                         state=str(t), attrs={"device_class": "temperature",
                                              "unit_of_measurement": "°C"})
            if not outdoor and R.random() < 0.3:
                self.add("sensor", room, "Luftfeuchtigkeit", "f",
                         ["luftfeuchtigkeit", "humidity"],
                         state=str(R.randint(35, 70)),
                         attrs={"device_class": "humidity",
                                "unit_of_measurement": "%"})
            if not outdoor and R.random() < 0.15:
                # a sensor at a thing, not a room: asked for by that thing
                self.add_spot_humidity(room)
            if not outdoor and R.random() < 0.2:
                # presence radar per room ("Ist jemand im Bad?"); v20 read the windows
                self.add("binary_sensor", room, "Anwesenheit", "f", ["presence"],
                         name=R.choice([f"Anwesenheit {room}", f"{room} Presence",
                                        f"Präsenz {room}", f"{room} Belegung"]),
                         state=R.choice(["on", "off"]),
                         attrs={"device_class": R.choice(["occupancy", "presence"])})
            if not outdoor and R.random() < 0.35:
                self.add("binary_sensor", room, "Fenster", "n",
                         ["fenster", "window"],
                         state=R.choice(["off", "off", "off", "on"]),
                         attrs={"device_class": "window"})
            if R.random() < 0.25:
                st = R.choice(TYPES["switch"])
                self.add("switch", room, st[0], st[1], st[2],
                         state=R.choice(["on", "off"]))
            if room in ("Wohnzimmer", "Schlafzimmer", "Küche", "Büro",
                        "Kinderzimmer") and R.random() < 0.4:
                mt = R.choice(TYPES["media_player"])
                brand = None
                if R.random() < 0.5:
                    brand = R.choice(BRAND_MEDIA)
                    mt = (brand[1], brand[2], [brand[0].lower().replace(" ", "_")
                                               .replace("-", "_")])
                playing = R.random() < 0.4
                attrs = {"volume_level": R.choice([0.2, 0.3, 0.35, 0.5])}
                if playing:
                    attrs.update(media_title=R.choice(
                        ["Tagesschau", "Bohemian Rhapsody", "Atemlos",
                         "Tatort", "Die Maus", "Morning Jazz"]),
                        media_artist=R.choice(["", "Queen", "Helene Fischer", ""]))
                self.add("media_player", room, mt[0], mt[1], mt[2],
                         name=brand[0] if brand and brand[0] not in self.used_names else None,
                         state="playing" if playing else R.choice(["off", "paused", "idle"]),
                         attrs={k: v for k, v in attrs.items() if v != ""})
            if not outdoor and R.random() < 0.12:
                self.add_voice_media(room)
            if room in ("Schlafzimmer", "Büro", "Wohnzimmer", "Dachboden") \
                    and R.random() < 0.2:
                ft = R.choice(TYPES["fan"])
                on = R.random() < 0.4
                self.add("fan", room, ft[0], ft[1], ft[2],
                         state="on" if on else "off",
                         attrs={"percentage": R.choice([33, 66, 100])} if on else {})
            if R.random() < 0.12:
                self.add("sensor", room, "Leistung", "f", ["leistung", "power"],
                         name=self._name(room, R.choice(["Steckdose Leistung", "Leistung"]), False),
                         state=str(R.choice([0, 3.2, 45, 120, 860, 2100])),
                         attrs={"device_class": "power", "unit_of_measurement": "W"})
        # house-wide devices
        if R.random() < 0.5:
            area = R.choice(self.rooms + [None])
            self.add("alarm_control_panel", None, "Alarmanlage", "f",
                     ["alarmanlage", "alarm"], name="Alarmanlage",
                     state=R.choice(["disarmed", "disarmed", "armed_away",
                                     "armed_home", "armed_night"]))
        if R.random() < 0.55:
            for lk in R.sample(LOCKS, R.choice([1, 1, 2])):
                room = R.choice(["Flur", "Eingang", None]) if lk[0] == "Haustür" else None
                room = room if room in self.rooms else None
                self.add("lock", room, lk[0], lk[1], lk[2], name=lk[0],
                         state=R.choice(["locked", "locked", "unlocked"]))
        if R.random() < 0.4:
            vt = R.choice(VACUUMS)
            vname = R.choice(BRAND_VACUUM) if R.random() < 0.6 else vt[0]
            self.add("vacuum", R.choice(self.rooms + [None, None]), vt[0], vt[1],
                     [vname.lower().replace(" ", "_")], name=vname,
                     state=R.choice(["docked", "docked", "cleaning", "paused"]))
        if R.random() < 0.25:
            mname = R.choice(MOWERS)
            room = "Garten" if "Garten" in self.rooms else None
            self.add("lawn_mower", room, "Mähroboter", "m",
                     [mname.lower().replace(" ", "_").replace("ä", "ae")], name=mname,
                     state=R.choice(["docked", "mowing", "paused"]))
        if R.random() < 0.2:
            room = R.choice([r for r in self.rooms if r in OUTDOOR] or [None])
            names = ["Bewässerung", "Wasserventil"]
            if room:
                names += [f"Bewässerung {room}", f"{room} Pflanzen", f"Pflanzen {room}"]
                if room == "Garten":
                    names.append("Gartenventil")
            self.add("valve", room, "Bewässerung", "f", ["bewaesserung", "irrigation"],
                     name=R.choice(names), state=R.choice(["open", "closed", "closed"]))
        if R.random() < 0.6:
            for sc in R.sample(SCENES, R.randint(1, 4)):
                self.add("scene", None, sc, "f", [sc.lower().replace(" ", "_")
                         .replace("ü", "ue").replace("ä", "ae").replace("ö", "oe")],
                         name=sc, state="2026-10-30T19:12:00+00:00")
        if R.random() < 0.35:
            for sc in R.sample(SCRIPTS, R.randint(1, 2)):
                self.add("script", None, sc, "n", [sc.lower().replace(" ", "_")
                         .replace("-", "_")], name=sc, state="off")
        out_t = round(R.uniform(-6, 31), 1)
        has_out = R.random() < 0.5
        if has_out:
            room, names = None, ["Außentemperatur", "Temperatur Außen",
                                 "Wetterstation Temperatur"]
            orooms = [r for r in self.rooms if r in OUTDOOR]
            if orooms and R.random() < 0.4:
                # weather stations sit on the balcony or in the garden
                room = R.choice(orooms)
                # "Balkon Temperatur" is outside although its name does not say so
                names = [f"Außentemperatur {room}", f"Temperatur {room}",
                         f"{room} Temperatur", f"{room} Thermometer"]
            self.add("sensor", room, "Außentemperatur", "f",
                     ["aussentemperatur", "outdoor_temperature"],
                     name=R.choice(names), state=f"{out_t:.1f}",
                     attrs={"device_class": "temperature",
                            "unit_of_measurement": "°C"})
        # heat pumps report their own outdoor sensor next to the climate entity
        if any(e.domain == "climate" for e in self.ents) and R.random() < 0.3:
            room = "Heizungsraum" if "Heizungsraum" in self.rooms and R.random() < 0.5 else None
            self.add("sensor", room, "Außentemperatur", "f",
                     ["heizung_outdoor_temperature", "zuhause_outdoor_temperature"],
                     name=R.choice(["Außentemperatur Haus", "Außentemperatur Heizung",
                                    "Heizung Außentemperatur"]),
                     state=f"{out_t + R.choice([-0.8, -0.4, 0.3, 0.6]):.1f}",
                     attrs={"device_class": "temperature",
                            "unit_of_measurement": "°C"})
            has_out = True
        # weather integrations add forecast and derived values; none of them
        # says how warm it is outside right now
        if R.random() < (0.55 if has_out else 0.2):
            for name, label, when, slugs in R.sample(WEATHER_SENSORS, R.randint(1, 3)):
                if name in self.used_names:
                    continue
                if label == "Vorhersage":
                    val = out_t + R.uniform(-4, 6) if when == "heute" else R.uniform(-6, 31)
                else:
                    val = out_t - R.uniform(0.5, 7)
                self.add("sensor", None, label, "f",
                         slugs, name=name,
                         state=f"{val:.1f}",
                         attrs={"device_class": "temperature", "unit_of_measurement": "°C",
                                "_when": when})
        if "Garage" in self.rooms and R.random() < 0.6:
            self.add("cover", "Garage", "Garagentor", "n",
                     ["garagentor", "garage_door"], name="Garagentor",
                     state=(st := R.choice(["open", "closed", "closed"])),
                     attrs={"current_position": 100 if st == "open" else 0})
        if R.random() < 0.35:
            for app, g, slug in R.sample(APPLIANCES, R.choice([1, 1, 2])):
                if any(n.startswith(app) for n in self.used_names):
                    continue
                rooms = [r for r in self.rooms if r in (
                    "Küche", "Waschraum", "Hauswirtschaftsraum", "Bad", "Badezimmer",
                    "Keller", "Abstellraum", "Büro")]
                room = R.choice(rooms + [None]) if rooms else None
                kind = R.choice(list(APP_RAW))
                sensor = self.add("sensor", room, "Status", "m", [slug, slug + "_status"],
                                  name=R.choice([app, app, f"{app} Status"]),
                                  state=R.choice(APP_RAW[kind]), attrs={"_kind": kind})
                power = self.add("switch", room, "Steckdose", "f",
                                 [slug + "_power", slug + "_steckdose"],
                                 name=R.choice([f"{app} Power", f"{app} Steckdose",
                                                f"{app} Strom"]),
                                 state="off" if kind == "off" and R.random() < 0.5 else "on")
                self.appliances.append((app, g, sensor, power))
        # robots report their battery as a sensor of its own ("Mählanie Akku");
        # "Wie voll ist der Akku vom Mähroboter?" reads that sensor, not the robot
        for robot in [e for e in self.ents if e.domain in ("vacuum", "lawn_mower")]:
            if R.random() < 0.6:
                self.add("sensor", robot.area, "Akku", "m",
                         [robot.eid.split(".")[1] + "_battery"],
                         name=R.choice([f"{robot.name} Akku", f"{robot.name} Batterie",
                                        f"{robot.name} Battery"]),
                         state=str(R.randint(8, 100)),
                         attrs={"device_class": "battery", "unit_of_measurement": "%",
                                "_robot": robot.eid})
        # Alexa devices bring switches named in English by the integration
        # ("Echo Show Do not disturb"); "Nicht stören" is that switch, muting
        # the speaker is something else (v18 muted the speaker)
        for mp in [e for e in self.ents if e.domain == "media_player" and e.name.startswith("Echo")]:
            if R.random() < 0.7:
                base = mp.name.replace(" Media Player", "")
                for suffix, slug in (("Do not disturb", "do_not_disturb"), ("Mute", "mute")):
                    if f"{base} {suffix}" not in self.used_names:
                        self.add("switch", mp.area, "", "m",
                                 [base.lower().replace(" ", "_") + "_" + slug],
                                 name=f"{base} {suffix}", state=R.choice(["on", "off", "off"]))
        vac = [e for e in self.ents if e.domain == "vacuum"]
        if vac and R.random() < 0.45:
            v = vac[0]
            for label, _ in R.sample(VACUUM_BUTTONS, R.choice([1, 2])):
                self.add("button", v.area, label, "f",
                         [v.eid.split(".")[1] + "_" + label.lower().replace(" ", "_")],
                         name=f"{v.name} {label}", state="unknown")
        valve_rooms = {e.area for e in self.ents if e.domain == "valve"}
        if R.random() < (0.5 if valve_rooms else 0.15):
            free = [r for r in self.rooms if r in OUTDOOR and r not in valve_rooms]
            # many installs leave the irrigation button without an area; its
            # name ("Bewässerung Garten") then is the only hint where it waters
            room = R.choice(free) if free and R.random() < 0.65 else None
            if room:
                names = (["Bewässerung Garten", "Gartenbewässerung"] if room == "Garten"
                         else [f"Bewässerung {room}"])
            elif "Garten" in valve_rooms:
                names = ["Bewässerung starten"]
            else:
                names = ["Bewässerung starten", "Bewässerung Garten", "Gartenbewässerung"]
            self.add("button", room, "Bewässerung", "f", ["bewaesserung_garten",
                     "irrigation_start"], name=R.choice(names), state="unknown")
        # door contacts: balcony/patio doors in living rooms, the front door
        # in the hall; names often say "Türe" while people say "Tür"
        if R.random() < 0.5:
            suffix = R.choice(["tür", "türe"])
            for room in [r for r in self.rooms if r in DOOR_ROOMS]:
                if R.random() < 0.55:
                    kind, slug = R.choice([("Balkon", "balkontuer"), ("Terrassen", "terrassentuer")])
                    name = R.choice([f"{kind}{suffix} {room}", f"{room} {kind}{suffix}"])
                    if name in self.used_names:
                        continue
                    self.add("binary_sensor", room, f"{kind}tür", "f", [slug, "door"],
                             name=name, state=R.choice(["off", "off", "on"]),
                             attrs={"device_class": "door"})
            if R.random() < 0.7:
                base = R.choice(["Wohnungstür", "Eingangstür", "Wohnungstür"])
                name = base + ("e" if suffix == "türe" else "")
                if name in self.used_names:
                    name = f"{name} Kontakt"
                hall = next((r for r in ("Flur", "Eingang") if r in self.rooms), None)
                self.add("binary_sensor", hall, base, "f", ["wohnungstuer_state", "front_door_contact"],
                         name=name, state=R.choice(["off", "off", "on"]),
                         attrs={"device_class": "door"})
        # electric car: charge level and range next to each other
        if R.random() < 0.3:
            car, art, cslug = R.choice(CARS)
            self.add("sensor", None, "Ladestand", "m", ["battery_hv_state_of_charge", f"{cslug}_soc"],
                     name=f"{car} Ladestand", state=str(R.randint(10, 100)),
                     attrs={"device_class": "battery", "unit_of_measurement": "%"})
            self.add("sensor", None, "Reichweite", "f",
                     [f"{cslug}_range_ev_remaining_range", f"{cslug}_reichweite"],
                     name=f"{car} Reichweite", state=str(R.randint(40, 450)),
                     attrs={"device_class": "distance", "unit_of_measurement": "km"})
        # heating systems expose their modes as switches next to the climate
        # entity ("Heizung Haus Abwesenheitsmodus")
        if any(e.domain == "climate" for e in self.ents) and R.random() < 0.3:
            mode, slug = R.choice(HEAT_MODES)
            base = R.choice(["Heizung", "Heizung Haus", "Thermostat", "Zuhause"])
            room = "Heizungsraum" if "Heizungsraum" in self.rooms and R.random() < 0.5 else None
            if f"{base} {mode}" not in self.used_names:
                self.add("switch", room, mode, "m", [f"heizung_{slug}", f"zuhause_{slug}"],
                         name=f"{base} {mode}", state=R.choice(["on", "off", "off"]))
        # group entities as they exist in many installs
        if len([e for e in self.ents if e.domain == "light"]) >= 3 and R.random() < 0.45:
            e = self.add("light", None, "__group__", "pl", ["alle_lichter", "all_lights"],
                         name=R.choice(["Alle Lichter", "Alle Lampen", "Licht Haus"]),
                         state=R.choice(["on", "off"]))
        if len([e for e in self.ents if e.domain == "cover"]) >= 3 and R.random() < 0.45:
            self.add("cover", None, "__group__", "pl", ["alle_rolladen", "all_covers"],
                     name=R.choice(["Alle Rolladen", "Alle Rollläden", "Rollos Haus"]),
                     state=R.choice(["open", "closed"]))
        if R.random() < 0.1:
            self.add_weather_station()
        # room groups of covers next to their members
        for room in self.rooms:
            if R.random() < 0.15:
                self.add_room_group(room)
        # floor groups: "Rollläden EG", "Licht Obergeschoss"; "die Rollläden im
        # Erdgeschoss" names the group, there is no area "Erdgeschoss"
        if R.random() < 0.35:
            floor, phrase, abbr = R.choice(FLOORS)
            dom = R.choice(["cover", "light"])
            word = R.choice(["Rollläden", "Rollos", "Rolladen", "Jalousien"]
                            if dom == "cover" else ["Licht", "Lichter", "Beleuchtung"])
            fname = R.choice([floor, floor, abbr])
            name = R.choice([f"{word} {fname}", f"{fname} {word}"])
            if len(self.of(dom, plain=True)) >= 2 and name not in self.used_names:
                st = R.choice(["open", "closed"] if dom == "cover" else ["on", "off"])
                e = self.add(dom, None, "__floor__", "pl",
                             [f"{word.lower().replace('ä', 'ae')}_{abbr.lower()}",
                              f"{dom}s_{floor.lower()}"], name=name, state=st,
                             attrs={"current_position": 100 if st == "open" else 0}
                             if dom == "cover" else {})
                e.obj = phrase
        # read-only distractors and odd names; fill up to the target size
        while len(self.ents) < size:
            self._distractor()

    def _distractor(self):
        room = R.choice(self.rooms + [None])
        k = R.randrange(10)
        rname = room or "Haus"
        if k == 0 and room:
            self.add("binary_sensor", room, "Anwesenheit", "f", ["presence"],
                     name=R.choice([f"Anwesenheit {room}", f"{room} Presence",
                                    f"Präsenz {room}"]),
                     state=R.choice(["on", "off"]), attrs={"device_class": "occupancy"})
        elif k == 1:
            self.add("binary_sensor", room, "Bewegung", "f", ["motion"],
                     name=R.choice([f"{rname} Motion", f"Bewegung {rname}"]),
                     state=R.choice(["on", "off"]), attrs={"device_class": "motion"})
        elif k == 2:
            plant = R.choice(PLANTS)
            self.add("sensor", room, "Bodenfeuchte", "f", ["plant_sensor", "moisture"],
                     name=f"{plant} Bodenfeuchte", state=str(R.randint(8, 70)),
                     attrs={"device_class": "moisture", "unit_of_measurement": "%"})
        elif k == 3:
            self.add("sensor", room, "Akku", "m", ["battery"],
                     name=R.choice(["USV Akku", "Auto Ladestand", "Rauchmelder Batterie",
                                    "Handy Akku", f"{rname} Sensor Batterie"]),
                     state=str(R.randint(5, 100)),
                     attrs={"device_class": "battery", "unit_of_measurement": "%"})
        elif k == 4:
            pr = R.choice(["Anycubic Kobra S1 Max", "Prusa MK4", "Bambu X1C"])
            part = R.choice(["Nozzle temperature", "Bed temperature", "Chamber temperature"])
            self.add("sensor", room, "Drucker", "m", ["printer"], name=f"{pr} {part}",
                     state=str(R.randint(22, 220)),
                     attrs={"device_class": "temperature", "unit_of_measurement": "°C"})
        elif k == 5:
            nm, unit = R.choice([("Windgeschwindigkeit", "km/h"), ("Windböen", "km/h"),
                                 ("Regenmenge", "mm/h"), ("Luftdruck", "hPa"),
                                 ("Wassertank Füllmenge", "L")])
            self.add("sensor", room, nm, "f", ["weather_station"], name=nm,
                     state=str(R.randint(0, 40)), attrs={"unit_of_measurement": unit})
        elif k == 6:
            self.add("sensor", room, "Status", "m", ["status"],
                     name=R.choice(["USV Status", "Trockner", "Waschmaschine Status",
                                    "Spülmaschine Programm"]),
                     state=R.choice(["idle", "OL", "running", "off"]))
        elif k == 7:
            nm = R.choice(TOGGLES)
            if nm not in self.used_names:
                self.add("input_boolean", None, nm, "m", [nm.lower()], name=nm,
                         state=R.choice(["on", "off"]))
        elif k == 8:
            nm = R.choice(JUNK_SWITCHES)
            if nm not in self.used_names:
                self.add("switch", room, nm, "m", [nm.lower().replace(" ", "_")
                         .replace("-", "_")], name=nm, state=R.choice(["on", "off"]))
        else:
            names = [n for n in [f"{rname} Temperatur", f"Temperatur {rname}",
                                    f"{rname} Thermometer"] if n not in self.used_names]
            if not names:
                return
            # in the garden or on the balcony this is an outdoor sensor
            self.add("sensor", room, "Außentemperatur" if room in OUTDOOR else "Temperatur",
                     "f", ["temperature"],
                     name=R.choice(names),
                     state=str(round(R.uniform(15, 26), 1)),
                     attrs={"device_class": "temperature", "unit_of_measurement": "°C"})

    # ---- queries ----
    def of(self, domain, room="*", plain=False):
        """Entities of a domain (never group entities). plain=True also drops
        covers that are not window covers (awning, garage door)."""
        return [e for e in self.ents if e.domain == domain
                and e.label not in ("__group__", "__roomgroup__")
                and not (plain and e.label in NO_GROUP_COVERS)
                and (room == "*" or e.area == room)]

    def room_group(self, domain, room):
        return next((e for e in self.ents if e.domain == domain and e.area == room
                     and e.label == "__roomgroup__"), None)

    def group(self, domain):
        return next((e for e in self.ents if e.domain == domain
                     and e.label == "__group__"), None)

    def system_prompt(self, location=None):
        # the speaker of the voice device is listed with the location only
        sat = self.sat_player if location and self.sat_player is not None \
            and self.sat_loc == location and self.sat_player in self.ents else None
        return S.build_system_prompt(
            [(e.eid, e.name, e.area) for e in self.ents], location, LANG, VERBOSITY,
            player=sat.eid if sat else None)

    def pick_sat_player(self, loc):
        """Half of the voice devices with a location have a speaker of
        their own; it may have to be added to the room."""
        self.sat_player, self.sat_loc = None, None
        if not loc or loc in OUTDOOR or R.random() < 0.5:
            return
        own = [e for e in self.of("media_player", loc) if e.voice]
        e = R.choice(own) if own else self.add_voice_media(loc)
        if e is not None and e.state != "unavailable":
            self.set_sat_player(e, loc)

    def set_sat_player(self, e, loc):
        """A player that wraps the satellite's own (Music Assistant) often
        has no area: then only the prompt line ties it to the device."""
        self.sat_player, self.sat_loc = e, loc
        if R.random() < 0.3:
            e.area = None

    def state_of(self, ents):
        # unreachable entities report no attribute values in Home Assistant
        return S.dumps([S.format_state(e.eid, e.name, e.state,
                                       {} if e.state == "unavailable" else e.attrs, LANG)
                        for e in ents])


# --------------------------------------------------------------------------
# references: how the user names a device or a group of devices
# --------------------------------------------------------------------------
@dataclass
class Ref:
    acc: str      # accusative phrase used in commands ("das Licht im Bad")
    nom: str      # nominative phrase for confirmations
    plural: bool
    ents: list
    area: str | None = None   # set for "das Licht im Bad": control by area


def ref_obj(e: Ent) -> Ref:
    """'das Licht am Spiegelschrank', 'die Rollläden im Erdgeschoss'."""
    noun, pl = R.choice(OBJ_NOUN[(e.domain, e.label == "__floor__")])
    return Ref(f"{noun} {e.obj}", f"{noun} {e.obj}", pl, [e])


def ref_single(h: House, e: Ent, allow_room_ref=True) -> Ref:
    if e.obj and R.random() < 0.6:
        return ref_obj(e)
    same_type_in_room = [x for x in h.ents if x.domain == e.domain
                         and x.area == e.area and x.label == e.label]
    same_type = [x for x in h.ents if x.domain == e.domain and x.label == e.label]
    opts = ["name", "name"]
    # "das Licht im Flur" / "die Lampe im Flur" mean every light of the room,
    # so a single lamp only gets these words when it is the room's only light
    generic = e.domain == "light" and e.label in ("Licht", "Lampe") \
        and len(h.of("light", e.area)) > 1
    if allow_room_ref and e.label and e.area and len(same_type_in_room) == 1 \
            and not generic:
        opts += ["type_room", "type_room"]
    if e.label and e.label not in ("__group__", "__floor__") and len(same_type) == 1 \
            and e.name != e.label:
        opts += ["type_only"]           # "den Fernseher" for "LG webOS Smart TV"
    choice = R.choice(opts)
    if choice == "type_only":
        return Ref(f"{ART_ACC[e.gender]} {e.label}", f"{ART_NOM[e.gender]} {e.label}",
                   e.plural, [e])
    if choice == "name":
        name = e.name if R.random() < 0.8 else e.name.lower()
        art = R.random() < 0.35 and e.label and e.name.endswith(e.label)
        if art:
            return Ref(f"{ART_ACC[e.gender]} {name}", f"{ART_NOM[e.gender]} {e.name}",
                       e.plural, [e])
        return Ref(name, e.name, e.plural, [e])
    prep = ROOM_BY_NAME[e.area][1]
    return Ref(f"{ART_ACC[e.gender]} {e.label} {prep}",
               f"{ART_NOM[e.gender]} {e.label} {prep}", e.plural, [e])


# group nouns per domain: (acc singular "das Licht", plural "die Lichter")
GROUP = {
    "light": [("das Licht", "das Licht", False), ("die Lichter", "die Lichter", True),
              ("die Lampen", "die Lampen", True), ("die Beleuchtung", "die Beleuchtung", False)],
    "cover": [("die Rollläden", "die Rollläden", True), ("die Rollos", "die Rollos", True),
              ("die Jalousien", "die Jalousien", True)],
    "climate": [("die Heizung", "die Heizung", False), ("die Heizungen", "die Heizungen", True)],
    "media_player": [("die Musik", "die Musik", False)],
}
ALL_GROUP = {
    "light": [("alle Lichter", "Alle Lichter"), ("alle Lampen", "Alle Lampen"),
              ("überall das Licht", "Das Licht im ganzen Haus")],
    "cover": [("alle Rollläden", "Alle Rollläden"), ("alle Rollos", "Alle Rollos")],
    "climate": [("alle Heizungen", "Alle Heizungen")],
}


def ref_room_group(domain, room, ents, location=None) -> Ref:
    acc, nom, pl = R.choice(GROUP[domain])
    area = room if domain in S.AREA_DOMAINS else None
    if location == room and R.random() < 0.7:
        return Ref(acc, nom, pl, ents, area)    # "Mach das Licht an"
    prep = ROOM_BY_NAME[room][1]
    return Ref(f"{acc} {prep}", f"{nom} {prep}", pl, ents, area)


# --------------------------------------------------------------------------
# message builders
# --------------------------------------------------------------------------
CALL_ID = iter(range(10**9))


def tool_call(name, args):
    cid = f"call_{next(CALL_ID) % 100000:05d}"
    if name == "control":
        LAST_CONTROL[:] = args["actions"]
    return {"role": "assistant", "content": None, "tool_calls": [
        {"id": cid, "type": "function",
         "function": {"name": name, "arguments": S.dumps(wire(name, args))}}]}, cid


def tool_msg(cid, content):
    return {"role": "tool", "tool_call_id": cid, "content": content}


def action(service, ents, data=None, area=None):
    """ents may be a Ref; its area (room group of lights) carries over.
    Area actions keep the resolved entity_id internally (state tracking,
    evaluation); tool_call() sends only the area to the model."""
    if isinstance(ents, Ref):
        area = area or ents.area
        ents = ents.ents
    a = {"service": service}
    if area is not None:
        a["area"] = area
    a["entity_id"] = [e.eid for e in ents]
    if data:
        a["data"] = data
    return a


def wire(name, args):
    """What the model writes: area actions without their resolved entity_id."""
    if name == "control":
        return {"actions": [{k: v for k, v in a.items()
                             if not (k == "entity_id" and "area" in a)}
                            for a in args["actions"]]}
    if name == "get_state" and args.get("area"):
        out = {"domain": args.get("domain", "light"), "area": args["area"]}
        if args.get("device_class"):
            out["device_class"] = args["device_class"]
        return out
    return args


LAST_CONTROL: list = []


def ok_result(actions=None):
    """Successful control result; area actions report what they switched."""
    actions = LAST_CONTROL if actions is None else actions
    if any("area" in a for a in actions):
        return S.control_result(None, [i for a in actions for i in a["entity_id"]])
    return S.control_result()


def voice(text: str) -> str:
    """Make user text look like speech-to-text output sometimes."""
    global _ASKED
    _ASKED = text.rstrip().endswith("?")
    r = R.random()
    if r < 0.25:
        text = text.rstrip("?.!")
    elif r < 0.35:
        text = text.rstrip("?.!").lower()
    return vary(text)


# imperatives that take "mal" after the verb: "Mach mal das Licht an"
MAL_VERBS = {"Mach", "Schalte", "Schalt", "Stell", "Stelle", "Dreh", "Spiel", "Setz", "Starte",
             "Öffne", "Schließ", "Schließe", "Fahr", "Sag", "Zeig", "Gib", "Mache", "Lass",
             "Pausiere", "Spring", "Wiederhole", "Beende", "Erhöhe", "Senke", "Leg"}


_ASKED = False


def vary(text: str) -> str:
    """Spoken variation around the sentence, the same for every case: fillers,
    politeness, "mal", the wake word heard twice, a repeated word. v19 knew
    too few ways of saying a command."""
    global _ASKED
    if not text or text[0] in "[(*.":
        return text
    low = text[0].lower() + text[1:] if not text[1:2].isupper() else text
    # a question stays one when voice() took its "?" away
    question = text.rstrip().endswith("?") or _ASKED
    _ASKED = False
    words = text.split(" ")
    r = R.random()
    if r < 0.05:
        return R.choice(["Hey, ", "Okay, ", "Du, ", "Bitte "]) + low
    if r < 0.09:
        return R.choice(["Äh, ", "Ähm, ", "Also, ", "So, ", "Ach ja, ", "Ja, ", "Hm, "]) + low
    if r < 0.11:
        return R.choice(["Alexa, ", "Hey Alexa, ", "Alexa "]) + low
    if r < 0.15 and not question:
        end = text[-1] if text[-1] in ".!" else ""
        return text.rstrip(".!") + R.choice([", bitte", " bitte", ", danke", " bitte schön",
                                              ", wenn's geht"]) + end
    if r < 0.17 and question:
        return R.choice(["Sag mal, ", "Sag mal ", "Du, sag mal, "]) + low
    if r < 0.22 and len(words) > 2 and words[0] in MAL_VERBS and words[1] != "mal":
        return " ".join([words[0], R.choice(["mal", "bitte", "mal bitte", "doch mal"])] + words[1:])
    if r < 0.25 and len(words) > 2:
        i = R.randrange(1, min(4, len(words)))
        filler = R.choice(["äh", "ähm", words[i - 1]])
        return " ".join(words[:i] + [filler] + words[i:])
    if r < 0.27 and len(words) > 3:
        # a word heard twice further back, next to a name or search term:
        # "Ist die Playlist Playlist Rock Anthems ..." searched "Playlist Rock
        # Anthems" (v33-v35); the repeat never belongs to an argument
        i = R.randrange(3, len(words))
        if words[i - 1][-1:].isalpha():
            return " ".join(words[:i] + [words[i - 1]] + words[i:])
    return text


def sein(pl):
    return "sind" if pl else "ist"


def confirm(ref: Ref, adj: str, part: str) -> str:
    """adj: state word ('an'), part: participle ('eingeschaltet')."""
    return R.choice([
        f"{cap(ref.nom)} {sein(ref.plural)} jetzt {adj}.",
        f"{cap(ref.nom)} {sein(ref.plural)} {adj}.",
        f"Ich habe {ref.acc} {part}.",
        f"Erledigt, {ref.nom} {sein(ref.plural)} {adj}.",
        f"Okay, {ref.nom} {sein(ref.plural)} jetzt {adj}.",
        "Erledigt.",
    ])


# --------------------------------------------------------------------------
# command intents: each returns (user_text, [actions], confirmation)
# --------------------------------------------------------------------------
def pick_target(h: House, domain, location=None, group_ok=True):
    """Return a Ref for one entity or a room group of `domain`."""
    plain = domain == "cover"
    ents = h.of(domain, plain=plain)
    if not ents:
        return None
    if FORCE.get("room_group") and domain == "cover":
        # v25 sent "die Rollläden im Wohnzimmer" to the room group and its
        # members at once: a room group replaces the members
        rooms = [r for r in h.rooms if h.room_group(domain, r)] or \
            [r for r in h.rooms if len(h.of(domain, r, plain=True)) >= 2]
        if not rooms:
            return None
        room = location if location in rooms and R.random() < 0.4 else R.choice(rooms)
        grp = h.room_group(domain, room) or h.add_room_group(room)
        if grp is None:
            return None
        return ref_room_group(domain, room, [grp], location)
    if group_ok and domain in GROUP and R.random() < 0.35:
        rooms = [r for r in h.rooms if h.of(domain, r, plain=plain)]
        if rooms:
            room = location if location in rooms and R.random() < 0.6 else R.choice(rooms)
            grp = h.room_group(domain, room)
            return ref_room_group(domain, room, [grp] if grp else h.of(domain, room, plain=plain),
                                  location)
    return ref_single(h, R.choice(ents))


def i_light_onoff(h, loc):
    ref = pick_target(h, "light", loc)
    if not ref:
        return None
    on = R.random() < 0.5
    if on:
        user = R.choice([
            "Mach {r} an", "Schalte {r} ein", "Schalt {r} an", "{r} an",
            "Bitte {r} einschalten", "Kannst du {r} anmachen?",
            "Mach bitte {r} an", "{r} einschalten", "Würdest du {r} einschalten?",
            "Ich brauche Licht, mach {r} an", "Schalte bitte {r} an.",
        ])
        return (user.format(r=ref.acc), [action("light.turn_on", ref)],
                confirm(ref, "an", "eingeschaltet"))
    user = R.choice([
        "Mach {r} aus", "Schalte {r} aus", "Schalt {r} aus", "{r} aus",
        "Bitte {r} ausschalten", "Kannst du {r} ausmachen?", "Mach bitte {r} aus.",
        "{r} ausschalten", "Würdest du {r} ausschalten?",
    ])
    return (user.format(r=ref.acc), [action("light.turn_off", ref)],
            confirm(ref, "aus", "ausgeschaltet"))


def i_light_room_phrase(h, loc):
    """'Licht im Bad an' / 'Es ist zu dunkel im Bad'."""
    rooms = [r for r in h.rooms if h.of("light", r)]
    if not rooms:
        return None
    room = R.choice(rooms)
    ents = h.of("light", room)
    prep = ROOM_BY_NAME[room][1]
    ref = Ref(f"das Licht {prep}", f"das Licht {prep}", False, ents, room)
    if R.random() < 0.5:
        user = R.choice([f"Licht {prep} an", f"Mach {prep} das Licht an",
                         f"Es ist zu dunkel {prep}", f"{prep} Licht an bitte",
                         f"Licht an {prep}"])
        return user, [action("light.turn_on", ref)], confirm(ref, "an", "eingeschaltet")
    user = R.choice([f"Licht {prep} aus", f"Mach {prep} das Licht aus",
                     f"Licht aus {prep}", f"{prep} das Licht ausmachen"])
    return user, [action("light.turn_off", ref)], confirm(ref, "aus", "ausgeschaltet")


def i_light_brightness(h, loc):
    ref = pick_target(h, "light", loc)
    if not ref:
        return None
    r = R.random()
    if r < 0.6:
        p = R.choice([10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100, 15, 5])
        user = R.choice([
            "Dimme {r} auf {p} Prozent", "Stell {r} auf {p} %",
            "{r} auf {p} Prozent", "Mach {r} auf {p} Prozent",
            "Setz {r} auf {p} Prozent Helligkeit",
        ]).format(r=ref.acc, p=p)
        conf = R.choice([f"{cap(ref.nom)} {sein(ref.plural)} jetzt auf {p} Prozent.",
                         f"Ich habe {ref.acc} auf {p} Prozent gestellt.", "Erledigt."])
        return user, [action("light.turn_on", ref, {"brightness_pct": p})], conf
    up = r < 0.8
    user = R.choice(["Mach {r} heller", "{r} heller", "Etwas heller {r} bitte"]
                    if up else
                    ["Mach {r} dunkler", "Dimme {r}", "{r} etwas dunkler"]).format(r=ref.acc)
    step = 20 if up else -20
    conf = (f"{cap(ref.nom)} {sein(ref.plural)} jetzt "
            f"{'heller' if up else 'dunkler'}.") if R.random() < 0.7 else "Erledigt."
    return user, [action("light.turn_on", ref, {"brightness_step_pct": step})], conf


def i_light_color(h, loc):
    ref = pick_target(h, "light", loc)
    if not ref:
        return None
    if R.random() < 0.75:
        de, en = R.choice(list(COLORS.items()))
        data = {"color_name": en}
    else:
        de, k = R.choice(list(COLOR_TEMPS.items()))
        data = {"color_temp_kelvin": k}
    user = R.choice(["Mach {r} {c}", "Stell {r} auf {c}", "Färbe {r} {c}",
                     "{r} in {c} bitte", "Kannst du {r} {c} machen?",
                     "Ich hätte gern {r} in {c}"]).format(r=ref.acc, c=de)
    leucht = "leuchten" if ref.plural else "leuchtet"
    conf = R.choice([f"{cap(ref.nom)} {leucht} jetzt {de}.",
                     f"Ich habe {ref.acc} auf {de} gestellt.", "Erledigt."])
    return user, [action("light.turn_on", ref, data)], conf


def i_switch(h, loc):
    ents = h.of("switch") + h.of("fan")
    if not ents:
        return None
    e = R.choice(ents)
    ref = ref_single(h, e)
    on = R.random() < 0.5
    svc = f"{e.domain}.turn_{'on' if on else 'off'}"
    if on:
        user = R.choice(["Schalte {r} ein", "Mach {r} an", "{r} an", "{r} einschalten",
                         "Kannst du {r} anschalten?", "Starte {r}"])
        conf = confirm(ref, "an", "eingeschaltet")
    else:
        user = R.choice(["Schalte {r} aus", "Mach {r} aus", "{r} aus", "{r} ausschalten",
                         "Kannst du {r} abschalten?"])
        conf = confirm(ref, "aus", "ausgeschaltet")
    return user.format(r=ref.acc), [action(svc, [e])], conf


def i_fan_pct(h, loc):
    ents = h.of("fan")
    if not ents:
        return None
    e = R.choice(ents)
    ref = ref_single(h, e)
    p = R.choice([25, 33, 50, 66, 75, 100])
    user = R.choice(["Stell {r} auf {p} Prozent", "{r} auf {p} %",
                     "Lass {r} mit {p} Prozent laufen"]).format(r=ref.acc, p=p)
    return user, [action("fan.set_percentage", [e], {"percentage": p})], \
        R.choice([f"{cap(ref.nom)} {sein(ref.plural)} auf {p} Prozent.", "Erledigt."])


def i_awning(h, loc):
    """Markise: ausfahren = open_cover, einfahren = close_cover."""
    ents = [e for e in h.of("cover") if e.label == "Markise"]
    if not ents:
        return None
    e = R.choice(ents)
    n = "die Markise" if len(ents) == 1 and R.random() < 0.7 else e.name
    if R.random() < 0.5:
        user = R.choice([f"Fahr {n} aus", f"{cap(n)} ausfahren", f"Mach {n} auf",
                         f"{cap(n)} raus", "Wir brauchen Schatten, fahr die Markise aus"])
        return user, [action("cover.open_cover", [e])], R.choice(
            ["Die Markise fährt aus.", "Erledigt, die Markise ist ausgefahren."])
    user = R.choice([f"Fahr {n} ein", f"{cap(n)} einfahren", f"Mach {n} zu",
                     f"{cap(n)} rein", "Es regnet, fahr die Markise ein"])
    return user, [action("cover.close_cover", [e])], R.choice(
        ["Die Markise fährt ein.", "Erledigt, die Markise ist eingefahren."])


def i_mower(h, loc):
    ents = h.of("lawn_mower")
    if not ents:
        return None
    e = ents[0]
    n = R.choice(["den Mähroboter", "den Rasenmäher", e.name])
    r = R.random()
    if r < 0.5:
        user = R.choice([f"Starte {n}", f"Lass {n} mähen", "Rasen mähen bitte",
                         f"Schick {n} los"])
        return user, [action("lawn_mower.start_mowing", [e])], f"{e.name} mäht jetzt."
    if r < 0.8:
        user = R.choice([f"Schick {n} in die Ladestation", f"{cap(n)} nach Hause",
                         f"Hol {n} rein"])
        return user, [action("lawn_mower.dock", [e])], f"{e.name} fährt zur Ladestation."
    user = R.choice([f"Pausiere {n}", f"Halte {n} an"])
    return user, [action("lawn_mower.pause", [e])], f"{e.name} ist pausiert."


AREA_PLANTS = {"Balkon": "die Balkonpflanzen", "Terrasse": "die Terrassenpflanzen",
          "Garten": "den Garten"}


def irrigation(h):
    return h.of("valve") + [e for e in h.of("button") if e.label == "Bewässerung"]


def irrigation_phrases(h, e):
    """How the user may name this irrigation device. With several devices only
    phrases that point to one of them (name or area) are valid."""
    several = len(irrigation(h)) > 1
    out = [] if several else ["Starte die Bewässerung", "Bewässere die Pflanzen"]
    if e.area:
        prep = ROOM_BY_NAME[e.area][1]
        out += [f"Starte die Bewässerung {prep}", f"Bewässere die Pflanzen {prep}",
                f"Gieß die Pflanzen {prep}"]
        if e.area in AREA_PLANTS:
            out.append(f"Bewässere {AREA_PLANTS[e.area]}")
    elif "garten" in e.name.lower():
        out += ["Bewässere den Garten", "Starte die Gartenbewässerung",
                "Gieß den Garten"]
    return out


def i_valve(h, loc):
    ents = h.of("valve")
    if not ents:
        return None
    e = R.choice(ents)
    several = len(irrigation(h)) > 1
    n = R.choice([e.name] if several else [e.name, "die Bewässerung", "das Ventil"])
    if R.random() < 0.5:
        user = R.choice([f"Öffne {n}", f"Schalte {n} an", f"Mach {n} auf"]
                        + irrigation_phrases(h, e) * 2)
        return user, [action("valve.open_valve", [e])], f"{e.name} ist geöffnet."
    user = R.choice([f"Schließe {n}", f"Schalte {n} aus", f"Mach {n} zu",
                     "Stopp die Bewässerung"])
    return user, [action("valve.close_valve", [e])], f"{e.name} ist geschlossen."


def i_toggle(h, loc):
    ents = h.of("input_boolean")
    if not ents:
        return None
    e = R.choice(ents)
    on = R.random() < 0.5
    n = e.name
    # "Urlaub" is also called "Urlaubsmodus"; it stays an input_boolean
    mode = n if n.endswith("modus") else f"{n}smodus"
    if mode != n and any(x.name == mode for x in h.ents):
        mode = n          # a script "Urlaubsmodus" exists: only the plain name is clear
    if on:
        user = R.choice([f"Aktiviere {n}", f"{n} an", f"Schalte {n} ein",
                         f"Aktiviere den {mode}", f"{mode} an", f"Schalte den {mode} ein",
                         f"Mach den {mode} an"])
        return user, [action("input_boolean.turn_on", [e])], f"{n} ist aktiviert."
    user = R.choice([f"Deaktiviere {n}", f"{n} aus", f"Schalte {n} aus",
                     f"Deaktiviere den {mode}", f"{mode} aus", f"Beende den {mode}"])
    return user, [action("input_boolean.turn_off", [e])], f"{n} ist deaktiviert."


def i_appliance(h, loc):
    """'Schalte den Trockner aus' -> the power switch, not the status sensor."""
    if not h.appliances:
        return None
    app, g, _sensor, power = R.choice(h.appliances)
    n = f"{ART_ACC[g]} {app}"
    if R.random() < 0.5:
        user = R.choice([f"Schalte {n} aus", f"Mach {n} aus", f"{app} aus",
                         f"Schalte {n} ab", f"Kannst du {n} ausschalten?"])
        return user, [action("switch.turn_off", [power])], R.choice(
            [f"{power.name} ist aus.", f"Ich habe {power.name} ausgeschaltet."])
    user = R.choice([f"Schalte {n} ein", f"Mach {n} an", f"{app} an",
                     f"Schalte {n} an"])
    return user, [action("switch.turn_on", [power])], R.choice(
        [f"{power.name} ist an.", f"Ich habe {power.name} eingeschaltet."])


def i_button(h, loc):
    ents = h.of("button")
    if not ents:
        return None
    e = R.choice(ents)
    vac = dict(VACUUM_BUTTONS)
    if e.label in vac:
        what = vac[e.label]
        user = R.choice([f"Starte {what}", f"Starte {what} vom Saugroboter",
                         f"Mach {what}", f"{e.name} starten"])
    elif e.label == "Bewässerung":
        user = R.choice(irrigation_phrases(h, e) + [f"Drück {e.name}"])
    else:
        user = R.choice([f"Drück {e.name}", f"Löse {e.name} aus"])
    return user, [action("button.press", [e])], R.choice(
        [f"{e.name} ist ausgelöst.", f"Ich habe {e.name} gestartet.", "Erledigt."])


# lamp names without a room (the names of the acceptance house are left out
# on purpose, so the acceptance test measures generalisation)
FREE_LIGHT_NAMES = ["Sternenhimmel", "Salzlampe", "Lavalampe", "Bilderleuchte", "Vitrine",
                    "Hue Go", "Nanoleaf", "Hue Play", "Wolkenlampe", "Mondlampe",
                    "Lichtleiste", "LED Bilderrahmen", "Weihnachtsstern", "Papierstern",
                    "Kugelleuchte", "Ecklampe", "Lampe Sofa", "Licht Sideboard", "Licht Bar",
                    "Licht Bett", "Licht Schrank", "Leuchte Fenster", "Stehleuchte",
                    "Hängelampe", "Lichterbogen", "Neonschild", "Govee Strip", "Tischleuchte",
                    "Licht Kommode", "Licht Spiegel", "Leselicht", "Lampe Ecke"]

# lamps named after the fixture they light. People say "das Licht am
# Spiegelschrank"; the fixture is part of the name, never an area (v18 asked
# for an area named after the fixture). (fixture, phrase after the noun)
# The fixtures of the public acceptance house (vanity cabinet, banister,
# bookcase) and its ground floor stay out of training, so the test still
# measures whether the model generalises.
OBJ_LIGHTS = [("Spiegelschrank", "am Spiegelschrank"), ("Treppe", "an der Treppe"),
              ("Kücheninsel", "an der Kücheninsel"),
              ("Theke", "an der Theke"), ("Kamin", "am Kamin"),
              ("Schreibtisch", "am Schreibtisch"), ("Aquarium", "am Aquarium"),
              ("Kleiderschrank", "im Kleiderschrank"), ("Hochbett", "am Hochbett"),
              ("Bilderwand", "an der Bilderwand"), ("Sideboard", "am Sideboard"),
              ("Esstisch", "über dem Esstisch"), ("Dunstabzug", "am Dunstabzug"),
              ("Hauseingang", "am Hauseingang"), ("Pergola", "an der Pergola")]
# floors are no areas in the device list; groups carry them in the name
# ("Rollläden EG"). (floor, phrase, abbreviation)
FLOORS = [("Obergeschoss", "im Obergeschoss", "OG"),
          ("Dachgeschoss", "im Dachgeschoss", "DG"), ("Untergeschoss", "im Untergeschoss", "UG")]
# the noun in front of the phrase: (accusative = nominative, plural)
OBJ_NOUN = {("light", False): [("das Licht", False), ("die Lampe", False),
                               ("die Beleuchtung", False), ("das Licht", False)],
            ("light", True): [("das Licht", False), ("die Lichter", True),
                              ("die Beleuchtung", False)],
            ("cover", True): [("die Rollläden", True), ("die Rollos", True),
                              ("die Jalousien", True)]}

DOOR_ROOMS = ("Wohnzimmer", "Esszimmer", "Küche", "Schlafzimmer", "Arbeitszimmer")
# (name, article, slug)
CARS = [("Enyaq", "der", "enyaq_iv80"), ("ID.3", "der", "id3"), ("Model 3", "das", "model_3"),
        ("Zoe", "die", "zoe"), ("Enyaq", "der", "enyaq"), ("e-Golf", "der", "egolf"),
        ("EQA", "der", "eqa")]

WEATHER_SENSORS = [  # (name, label, day, slugs)
    ("Vorhersage Temperatur heute", "Vorhersage", "heute",
     ["vorhersage_temperatur_heute", "forecast_temperature_today"]),
    ("Vorhersage Temperatur morgen", "Vorhersage", "morgen",
     ["vorhersage_temperatur_morgen", "forecast_temperature_tomorrow"]),
    ("Höchsttemperatur heute", "Vorhersage", "heute",
     ["hoechsttemperatur_heute", "forecast_high_today"]),
    ("Höchsttemperatur morgen", "Vorhersage", "morgen",
     ["hoechsttemperatur_morgen", "forecast_high_tomorrow"]),
    ("Gefühlte Temperatur", "Wetterwert", None, ["gefuehlte_temperatur", "feels_like_temperature"]),
    ("Taupunkt", "Wetterwert", None, ["taupunkt", "dew_point"]),
]

HEAT_MODES = [("Abwesenheitsmodus", "away_mode"), ("Eco-Modus", "eco_mode"),
              ("Frostschutz", "frost_protection")]


def i_heating_mode(h, loc):
    """'Aktiviere den Abwesenheitsmodus der Heizung' -> the mode switch, not
    the climate entity."""
    modes = [e for e in h.ents if e.domain == "switch"
             and e.label in [m for m, _ in HEAT_MODES]]
    if not modes or not h.of("climate"):
        return None
    e = R.choice(modes)
    m = e.label
    on = R.random() < 0.6
    if on:
        user = R.choice([f"Aktiviere den {m} der Heizung", f"Schalte die Heizung in den {m}",
                         f"Heizung auf {m}", f"{m} an", f"Mach den {m} an",
                         f"Stell die Heizung auf {m}", f"Schalte den {m} ein"])
    else:
        user = R.choice([f"Deaktiviere den {m} der Heizung", f"{m} aus",
                         f"Schalte den {m} aus", f"Beende den {m} der Heizung",
                         f"Mach den {m} der Heizung aus"])
    adj, part = ("an", "eingeschaltet") if on else ("aus", "ausgeschaltet")
    return (user, [action("switch.turn_on" if on else "switch.turn_off", [e])],
            R.choice([f"{e.name} ist jetzt {adj}.", f"Ich habe {e.name} {part}."]))


def i_irrigation(h, loc):
    """Several irrigation devices: the phrase must pick the right one
    ("Bewässere die Balkonpflanzen" -> balcony valve, not the garden button)."""
    devs = irrigation(h)
    if len(devs) < 2:
        return None
    e = R.choice(devs)
    phrases = irrigation_phrases(h, e)
    if not phrases:
        return None
    user = R.choice(phrases)
    if e.domain == "valve":
        return user, [action("valve.open_valve", [e])], R.choice(
            [f"{e.name} ist geöffnet.", f"Ich habe {e.name} geöffnet."])
    return user, [action("button.press", [e])], R.choice(
        [f"{e.name} ist ausgelöst.", f"Ich habe {e.name} gestartet."])


def i_irrigation_pair(h, loc):
    """A plant valve on the balcony or patio next to an area-less garden
    button, as many real installs have it. "Bewässere die Balkonpflanzen"
    opens the valve, "Bewässere den Garten" presses the button (v13 mixed
    them up because this pairing was rare in the data)."""
    rooms = [r for r in h.rooms if r in ("Balkon", "Terrasse")]
    if not rooms or irrigation(h):
        return None
    room = R.choice(rooms)
    valve = h.add("valve", room, "Bewässerung", "f", ["pflanzen", "bewaesserung"],
                  name=R.choice([f"{room} Pflanzen", f"Pflanzen {room}",
                                 f"Bewässerung {room}", "Wasserventil"]),
                  state=R.choice(["open", "closed", "closed"]))
    button = h.add("button", None, "Bewässerung", "f", ["bewaesserung_garten"],
                   name=R.choice(["Bewässerung Garten", "Gartenbewässerung"]),
                   state="unknown")
    if R.random() < 0.6:
        prep = ROOM_BY_NAME[room][1]
        user = R.choice([f"Bewässere {AREA_PLANTS[room]}", f"Gieß die Pflanzen {prep}",
                         f"Starte die Bewässerung {prep}", f"Bewässere die Pflanzen {prep}"])
        return user, [action("valve.open_valve", [valve])], R.choice(
            [f"{valve.name} ist geöffnet.", f"Ich habe {valve.name} geöffnet."])
    user = R.choice(["Bewässere den Garten", "Starte die Gartenbewässerung",
                     "Gieß den Garten", "Starte die Bewässerung im Garten"])
    return user, [action("button.press", [button])], R.choice(
        [f"{button.name} ist ausgelöst.", f"Ich habe {button.name} gestartet."])


def i_cover(h, loc):
    ref = pick_target(h, "cover", loc)
    if not ref:
        return None
    r = R.random()
    if r < 0.4:
        user = R.choice(["Öffne {r}", "Mach {r} auf", "Fahr {r} hoch", "{r} hoch",
                         "{r} öffnen", "Zieh {r} hoch", "Kannst du {r} öffnen?"])
        return (user.format(r=ref.acc), [action("cover.open_cover", ref.ents)],
                confirm(ref, "offen", "geöffnet"))
    if r < 0.8:
        user = R.choice(["Schließe {r}", "Mach {r} zu", "Fahr {r} runter", "{r} runter",
                         "{r} schließen", "Lass {r} herunter", "Kannst du {r} schließen?"])
        return (user.format(r=ref.acc), [action("cover.close_cover", ref.ents)],
                confirm(ref, "geschlossen", "geschlossen"))
    if r < 0.88:
        user = R.choice(["Stopp {r}", "Halte {r} an", "{r} stopp", "Stoppe {r}"])
        return (user.format(r=ref.acc), [action("cover.stop_cover", ref.ents)],
                R.choice(["Gestoppt.", f"Ich habe {ref.acc} angehalten.", "Erledigt."]))
    p, phrase = R.choice([(50, "halb"), (30, "auf 30 Prozent"), (70, "auf 70 Prozent"),
                          (20, "auf 20 Prozent"), (80, "auf 80 Prozent"),
                          (50, "auf 50 Prozent"), (10, "auf 10 Prozent")])
    if phrase == "halb":
        user = R.choice(["Mach {r} halb zu", "Fahr {r} halb runter", "{r} halb"]).format(r=ref.acc)
    else:
        user = R.choice(["Fahr {r} {ph}", "Stell {r} {ph}", "{r} {ph}"]).format(r=ref.acc, ph=phrase)
    return user, [action("cover.set_cover_position", ref.ents, {"position": p})], \
        R.choice([f"{cap(ref.nom)} {sein(ref.plural)} jetzt auf {p} Prozent.", "Erledigt."])


def pick_radiator(forms):
    """In the radiator-next-to-split-unit case only the phrasings that name the radiator."""
    if FORCE.get("radiator_ac"):
        return R.choice([f for f in forms if "heizkörper" in f.lower()])
    return R.choice(forms)


def i_climate(h, loc):
    ents = h.of("climate")
    if not ents:
        return None
    # "die Heizung im Wohnzimmer" is the radiator, never the split unit
    rooms = sorted({e.area for e in ents if e.area and e.label != "Klimaanlage"})
    if FORCE.get("radiator_ac"):
        # v36 (fr) set the split unit for "le radiateur de la salle commune":
        # a case of its own for a radiator named in a room with a split unit
        rooms = [x for x in rooms if any(e.label == "Klimaanlage" for e in h.of("climate", x))]
        if not rooms:
            return None
    r = 0 if FORCE.get("radiator_ac") else R.random()
    if r < 0.75:
        t = R.choice([17, 18, 19, 19.5, 20, 20.5, 21, 21.5, 22, 22.5, 23, 24, 25])
        if (FORCE.get("radiator_ac") or R.random() < 0.4) and rooms:
            room = loc if loc in rooms and R.random() < 0.5 else R.choice(rooms)
            tgt = [e for e in h.of("climate", room) if e.label != "Klimaanlage"]
            if FORCE.get("radiator_ac") and len(tgt) == 1 and R.random() < 0.5 \
                    and f"Heizkörper {room}" not in h.used_names:
                # v37 0.5B: "Heizkörper Stube" next to "Splitgerät Stube" was taken for the
                # split unit; the radiator is often named by its kind
                tgt[0].name = f"Heizkörper {room}"
                h.used_names.add(tgt[0].name)
            prep = ROOM_BY_NAME[room][1]
            user = pick_radiator([f"Stell die Heizung {prep} auf {{t}} Grad",
                             f"Heizung {prep} auf {{t}} Grad",
                             f"Mach es {prep} {{t}} Grad warm",
                             f"Ich möchte {prep} {{t}} Grad",
                             # a split unit in the same room is never the radiator
                             f"Stell den Heizkörper {prep} auf {{t}} Grad",
                             f"Heizkörper {prep} auf {{t}} Grad"]).format(t=de_num(t))
            nom = f"die Heizung {prep}"
            pl = False
        else:
            e = R.choice(ents)
            ref = ref_single(h, e)
            tgt = [e]
            user = R.choice(["Stell {r} auf {t} Grad", "{r} auf {t} Grad",
                             "Setze {r} auf {t} Grad", "Dreh {r} auf {t} Grad"]
                            ).format(r=ref.acc, t=de_num(t))
            nom, pl = ref.nom, ref.plural
        conf = R.choice([f"{cap(nom)} {sein(pl)} jetzt auf {de_num(t)} Grad eingestellt.",
                         f"Ich habe {nom} auf {de_num(t)} Grad gestellt."
                         if not nom.startswith("der ") else "Erledigt.",
                         f"Erledigt, {de_num(t)} Grad."])
        return user, [action("climate.set_temperature", tgt, {"temperature": t})], conf
    e = R.choice(ents)
    ref = ref_single(h, e)
    on = r < 0.85
    if on:
        user = R.choice(["Schalte {r} ein", "Mach {r} an", "{r} an"]).format(r=ref.acc)
        return user, [action("climate.turn_on", [e])], confirm(ref, "an", "eingeschaltet")
    user = R.choice(["Schalte {r} aus", "Mach {r} aus", "{r} aus"]).format(r=ref.acc)
    return user, [action("climate.turn_off", [e])], confirm(ref, "aus", "ausgeschaltet")


AC = "Klimaanlage"


def climate_rooms(h, want_ac, other):
    """Rooms holding a split unit (want_ac) or a radiator; other: with/without the other kind."""
    out = []
    for room in h.rooms:
        cl = h.of("climate", room)
        ac = any(e.label == AC for e in cl)
        rad = any(e.label != AC for e in cl)
        have, has_other = (ac, rad) if want_ac else (rad, ac)
        if have and has_other == other:
            out.append(room)
    return sorted(out)


def i_climate_ac(h, loc):
    """v37: the split unit named in a room that also has a radiator -> only the
    split unit (the counterpart of command:radiator_next_to_ac)."""
    rooms = climate_rooms(h, True, True)
    if not rooms:
        return None
    room = loc if loc in rooms and R.random() < 0.5 else R.choice(rooms)
    tgt = [e for e in h.of("climate", room) if e.label == AC]
    prep = ROOM_BY_NAME[room][1]
    r = R.random()
    if r < 0.7:
        t = R.choice([18, 19, 20, 21, 21.5, 22, 22.5, 23, 24, 25, 26])
        user = R.choice([f"Stell die Klimaanlage {prep} auf {{t}} Grad",
                         f"Klimaanlage {prep} auf {{t}} Grad",
                         f"Stell die Klima {prep} auf {{t}} Grad",
                         f"Setz die Klimaanlage {prep} auf {{t}} Grad",
                         f"Das Splitgerät {prep} auf {{t}} Grad"]).format(t=de_num(t))
        conf = R.choice([f"Die Klimaanlage {prep} ist jetzt auf {de_num(t)} Grad eingestellt.",
                         f"Erledigt, {de_num(t)} Grad."])
        return user, [action("climate.set_temperature", tgt, {"temperature": t})], conf
    if r < 0.85:
        user = R.choice([f"Mach die Klimaanlage {prep} an", f"Schalte die Klima {prep} ein",
                         f"Klimaanlage {prep} an"])
        return user, [action("climate.turn_on", tgt)], f"Die Klimaanlage {prep} ist jetzt an."
    user = R.choice([f"Mach die Klimaanlage {prep} aus", f"Schalte die Klima {prep} aus",
                     f"Klimaanlage {prep} aus"])
    return user, [action("climate.turn_off", tgt)], f"Die Klimaanlage {prep} ist jetzt aus."


def s_climate_missing(h, loc):
    """v37: radiator asked for in a room with only a split unit, or the split unit
    in a room with only a radiator -> no tool call, the other device is named
    and switched only after the user agrees."""
    want_ac = R.random() < 0.5
    rooms = climate_rooms(h, not want_ac, False)
    if not want_ac and not rooms:
        # split-unit-only rooms are rare in the house generator: fit one
        free = [r for r in h.rooms if r not in OUTDOOR + UTILITY + ("Garage",)
                and not h.of("climate", r)]
        if not free:
            return None
        room = R.choice(free)
        h.add("climate", room, AC, "f", ["klima", "split_unit"],
              name=R.choice([None, f"Split {room}", f"{room} Splitgerät", f"Splitgerät {room}"]),
              state=R.choice(["off", "off", "cool", "heat_cool"]),
              attrs={"current_temperature": round(R.uniform(19, 26), 1),
                     "temperature": R.choice([21, 22, 23, 24])})
        rooms = [room]
    if not rooms:
        return None
    room = loc if loc in rooms and R.random() < 0.4 else R.choice(rooms)
    prep = ROOM_BY_NAME[room][1]
    alt = R.choice([e for e in h.of("climate", room) if (e.label == AC) != want_ac])
    t = R.choice([19, 20, 21, 22, 23, 24])
    turn_on = R.random() < 0.3
    n = de_num(t)
    if want_ac:
        user = R.choice([f"Mach die Klimaanlage {prep} an", f"Klimaanlage {prep} an"] if turn_on else
                        [f"Stell die Klimaanlage {prep} auf {n} Grad",
                         f"Klimaanlage {prep} auf {n} Grad"])
        kein, other = "keine Klimaanlage", "nur die Heizung"
    else:
        user = R.choice([f"Mach den Heizkörper {prep} an", f"Heizkörper {prep} an"] if turn_on else
                        [f"Stell den Heizkörper {prep} auf {n} Grad",
                         f"Heizkörper {prep} auf {n} Grad",
                         f"Dreh den Heizkörper {prep} auf {n} Grad"])
        kein, other = "keinen Heizkörper", "nur die Klimaanlage"
    verb = "einschalten" if turn_on else "einstellen"
    ans = R.choice([f"{cap(prep)} gibt es {kein}, {other} ({alt.name}). Soll ich sie stattdessen {verb}?",
                    f"{cap(prep)} finde ich {kein}. Dort gibt es {other}, {alt.name}. Soll ich die nehmen?",
                    f"{cap(prep)} habe ich {kein} in der Geräteliste, {other}: {alt.name}. Soll ich sie {verb}?"])
    msgs = base_msgs(h, loc) + [{"role": "user", "content": voice(user)},
                                {"role": "assistant", "content": ans}]
    r = R.random()
    if r < 0.35:
        act = [action("climate.turn_on", [alt])] if turn_on else \
            [action("climate.set_temperature", [alt], {"temperature": t})]
        msgs.append({"role": "user", "content": voice(R.choice(
            ["Ja", "Ja, bitte", "Okay, dann die", "Ja, mach das", f"Ja, {alt.name}"]))})
        call, cid = tool_call("control", {"actions": act})
        msgs += [call, tool_msg(cid, ok_result()),
                 {"role": "assistant", "content": R.choice(
                     [f"{alt.name} ist jetzt an." if turn_on else
                      f"{alt.name} ist jetzt auf {de_num(t)} Grad eingestellt.", "Erledigt."])}]
        gold = [["control", {"actions": act}]]
        return msgs, {"cat": "followup", "gold": gold, "gold_last": gold}
    if r < 0.55:
        msgs += [{"role": "user", "content": voice(R.choice(
                     ["Nein, lass", "Nein, danke", "Nee, dann nicht", "Nein"]))},
                 {"role": "assistant", "content": R.choice(["Okay.", "Alles klar, dann nicht."])}]
    return msgs, {"cat": "unknown", "gold": []}


def i_lock(h, loc):
    ents = h.of("lock")
    if not ents:
        return None
    e = R.choice(ents)
    ref = ref_single(h, e, allow_room_ref=False)
    if ref.acc == e.name and R.random() < 0.7:
        ref = Ref(f"{ART_ACC[e.gender]} {e.name}", f"{ART_NOM[e.gender]} {e.name}",
                  False, [e])
    if R.random() < 0.55:
        user = R.choice(["Schließ {r} ab", "Sperre {r} ab", "Verriegle {r}",
                         "Ist {r} zu? Schließ sie bitte ab", "{r} abschließen"])
        user = user.replace("Schließ sie", "Schließ " + ("ihn" if e.gender == "m" else "sie" if e.gender == "f" else "es")) \
            if "sie bitte" in user else user
        return (user.format(r=ref.acc), [action("lock.lock", [e])],
                confirm(ref, "abgeschlossen", "abgeschlossen"))
    user = R.choice(["Schließ {r} auf", "Entriegle {r}", "Sperr {r} auf", "{r} aufschließen",
                     "Öffne das Schloss von {n}"])
    return (user.format(r=ref.acc, n=e.name), [action("lock.unlock", [e])],
            confirm(ref, "aufgeschlossen", "aufgeschlossen"))


def i_alarm(h, loc):
    ents = h.of("alarm_control_panel")
    if not ents:
        return None
    e = ents[0]
    code = None
    if R.random() < 0.12:
        code = "".join(R.choices(string.digits, k=4))
    r = R.random()
    if r < 0.3:
        svc, user = "alarm_control_panel.alarm_arm_away", R.choice([
            "Schalte die Alarmanlage scharf", "Aktiviere die Alarmanlage",
            "Ich gehe jetzt, mach die Alarmanlage scharf", "Alarmanlage an",
            "Alarmanlage auf abwesend"])
        conf = R.choice(["Die Alarmanlage ist scharf geschaltet.",
                         "Die Alarmanlage ist jetzt aktiv (abwesend)."])
    elif r < 0.45:
        svc, user = "alarm_control_panel.alarm_arm_home", R.choice([
            "Alarmanlage auf Zuhause", "Schalte die Alarmanlage auf anwesend",
            "Aktiviere die Alarmanlage im Modus Zuhause"])
        conf = "Die Alarmanlage ist im Modus Zuhause scharf."
    elif r < 0.6:
        svc, user = "alarm_control_panel.alarm_arm_night", R.choice([
            "Alarmanlage für die Nacht scharf schalten", "Nachtmodus für die Alarmanlage",
            "Aktiviere die Alarmanlage im Nachtmodus"])
        conf = "Die Alarmanlage ist im Nachtmodus scharf."
    else:
        svc, user = "alarm_control_panel.alarm_disarm", R.choice([
            "Schalte die Alarmanlage aus", "Alarmanlage unscharf", "Deaktiviere die Alarmanlage",
            "Ich bin zu Hause, mach die Alarmanlage aus", "Alarmanlage aus"])
        conf = R.choice(["Die Alarmanlage ist unscharf geschaltet.",
                         "Die Alarmanlage ist jetzt deaktiviert."])
    if code:
        user += f", Code {code}"
    return user, [action(svc, [e], {"code": code} if code else None)], conf


def i_media(h, loc):
    ents = h.of("media_player")
    if not ents:
        return None
    e = R.choice(ents)
    ref = ref_single(h, e)
    r = R.random()
    opts = [
        ("media_player.media_pause", ["Pausiere {r}", "Pause auf {n}", "{r} pausieren",
                                      "Halte die Wiedergabe auf {n} an", "Mach Pause auf {n}",
                                      "Pausier die Musik auf {n}", "Halt {r} mal an",
                                      "Unterbrich die Wiedergabe auf {n}"], None,
         "Pausiert."),
        ("media_player.media_play", ["Spiel weiter auf {n}", "Setz die Wiedergabe auf {n} fort",
                                     "Play auf {n}", "Mach auf {n} weiter",
                                     "Lass die Musik auf {n} weiterlaufen", "Weiterspielen auf {n}",
                                     "Setz {r} fort"], None,
         "Die Wiedergabe läuft weiter."),
        ("media_player.media_next_track", ["Nächster Titel auf {n}", "Spring auf {n} zum nächsten Lied",
                                           "Nächstes Lied auf {n}", "Überspring das Lied auf {n}",
                                           "Skip auf {n}", "Spiel auf {n} das nächste Lied"], None, "Nächster Titel."),
        ("media_player.volume_up", ["Mach {r} lauter", "{r} lauter", "Dreh {r} lauter",
                                     "Dreh {r} auf", "Mach {r} etwas lauter"], None, "Lauter gestellt."),
        ("media_player.volume_down", ["Mach {r} leiser", "{r} leiser", "Dreh {r} leiser",
                                       "Dreh {r} runter", "Mach {r} etwas leiser"], None, "Leiser gestellt."),
        ("media_player.turn_off", ["Schalte {r} aus", "Mach {r} aus", "{r} aus"], None,
         confirm(ref, "aus", "ausgeschaltet")),
        ("media_player.turn_on", ["Schalte {r} ein", "Mach {r} an"], None,
         confirm(ref, "an", "eingeschaltet")),
    ]
    if r < 0.2:
        v = R.choice([10, 20, 25, 30, 40, 50, 60, 80])
        user = R.choice(["Stell die Lautstärke von {n} auf {v} Prozent",
                         "Lautstärke {n} auf {v} Prozent",
                         "Mach {r} auf {v} Prozent Lautstärke"]).format(r=ref.acc, n=e.name, v=v)
        return user, [action("media_player.volume_set", [e], {"volume_level": v / 100})], \
            f"Die Lautstärke ist jetzt auf {v} Prozent."
    svc, users, data, conf = R.choice(opts)
    return R.choice(users).format(r=ref.acc, n=e.name), [action(svc, [e], data)], conf


def i_vacuum(h, loc):
    ents = h.of("vacuum")
    if not ents:
        return None
    e = ents[0]
    n = R.choice([f"{ART_ACC[e.gender]} {e.name}" if e.name == e.label else e.name,
                  "den Staubsauger", "den Saugroboter", "den Staubsauger"])
    r = R.random()
    if r < 0.5:
        user = R.choice([f"Starte {n}", f"Lass {n} saugen", f"{cap(n)} starten",
                         "Staubsaugen bitte", f"Schick {n} los"])
        return user, [action("vacuum.start", [e])], R.choice(
            [f"{e.name} legt los.", "Der Sauger startet."])
    if r < 0.8:
        user = R.choice([f"Schick {n} zur Ladestation", f"{cap(n)} zurück zur Basis",
                         f"Schick {n} nach Hause"])
        return user, [action("vacuum.return_to_base", [e])], \
            f"{e.name} fährt zurück zur Ladestation."
    # a player in the same room: "Pausiere S8 MaxV Ultra" paused the
    # soundbar next to it (v33-v35); the name decides, not the verb
    rooms = [p.area for p in h.of("media_player") if p.area]
    if rooms and R.random() < 0.6:
        e.area = R.choice(rooms)
    if R.random() < 0.5:
        n = e.name
    user = R.choice([f"Pausiere {n}", f"{cap(n)} anhalten", f"Halte {n} an", f"{cap(n)} pausieren",
                     f"Pause für {n}"])
    return user, [action("vacuum.pause", [e])], f"{e.name} ist pausiert."


def i_scene(h, loc):
    ents = h.of("scene") + h.of("script") + h.of("button")
    if not ents:
        return None
    e = R.choice(ents)
    if e.domain == "scene":
        user = R.choice([f"Aktiviere die Szene {e.name}", f"Szene {e.name}",
                         f"{e.name} aktivieren", f"Starte die Szene {e.name}",
                         f"Mach {e.name}"])
        return user, [action("scene.turn_on", [e])], R.choice(
            [f"Die Szene {e.name} ist aktiv.", f"Szene {e.name} aktiviert.", "Erledigt."])
    if e.domain == "script":
        user = R.choice([f"Führe {e.name} aus", f"Starte {e.name}", f"{e.name} starten",
                         f"Skript {e.name}"])
        return user, [action("script.turn_on", [e])], R.choice(
            [f"{e.name} läuft.", f"Ich habe {e.name} gestartet.", "Erledigt."])
    return None


def i_all(h, loc):
    domain = R.choice(["light", "light", "cover"])
    ents = [e for e in h.of(domain, plain=True) if e.label != "__floor__"]
    if len(ents) < 2:
        return None
    # a group entity ("Alle Lichter") replaces the list of members
    if (grp := h.group(domain)) is not None:
        ents = [grp]
    acc, nom = R.choice(ALL_GROUP[domain])
    whole = S.ALL_AREAS if domain in S.AREA_DOMAINS and h.group(domain) is None else None
    ref = Ref(acc, nom, not acc.startswith("überall"), ents, whole)
    if domain == "light":
        if R.random() < 0.6:
            user = R.choice([f"Mach {acc} aus", f"Schalte {acc} aus", f"{cap(acc)} aus",
                             "Licht überall aus"])
            return user, [action("light.turn_off", ref)], R.choice(
                [f"{nom} {sein(ref.plural)} aus.", "Alle Lichter sind aus.", "Erledigt."])
        user = R.choice([f"Mach {acc} an", f"Schalte {acc} ein", f"{cap(acc)} an"])
        return user, [action("light.turn_on", ref)], R.choice(
            [f"{nom} {sein(ref.plural)} an.", "Alle Lichter sind an.", "Erledigt."])
    if R.random() < 0.6:
        user = R.choice([f"Schließe {acc}", f"Mach {acc} zu", f"{cap(acc)} runter",
                         f"Fahr {acc} runter"])
        return user, [action("cover.close_cover", ents)], R.choice(
            [f"{nom} sind geschlossen.", "Erledigt, alles zu."])
    user = R.choice([f"Öffne {acc}", f"Mach {acc} auf", f"{cap(acc)} hoch", f"Fahr {acc} hoch"])
    return user, [action("cover.open_cover", ents)], R.choice(
        [f"{nom} sind offen.", "Erledigt, alles offen."])


def i_fixture(h, loc):
    """'Mach das Licht am Spiegelschrank an', 'Fahr die Rollläden im
    Erdgeschoss runter': the words after the preposition belong to a device
    name, not to an area. v18 asked for an area named after the fixture or said
    the house had no areas."""
    ents = [e for e in h.ents if e.obj]
    if not ents:
        return None
    e = R.choice(ents)
    ref = ref_obj(e)
    if e.domain == "light":
        if R.random() < 0.55:
            user = R.choice(["Mach {r} an", "Schalte {r} ein", "{r} an", "Kannst du {r} anmachen?",
                             "Schalt bitte {r} an"])
            return (user.format(r=ref.acc), [action("light.turn_on", [e])],
                    confirm(ref, "an", "eingeschaltet"))
        user = R.choice(["Mach {r} aus", "Schalte {r} aus", "{r} aus", "Kannst du {r} ausmachen?"])
        return (user.format(r=ref.acc), [action("light.turn_off", [e])],
                confirm(ref, "aus", "ausgeschaltet"))
    r = R.random()
    if r < 0.35:
        user = R.choice(["Fahr {r} hoch", "Öffne {r}", "Mach {r} auf", "{r} hoch"])
        return (user.format(r=ref.acc), [action("cover.open_cover", [e])],
                confirm(ref, "offen", "geöffnet"))
    if r < 0.7:
        user = R.choice(["Fahr {r} runter", "Schließe {r}", "Mach {r} zu", "Lass {r} herunter"])
        return (user.format(r=ref.acc), [action("cover.close_cover", [e])],
                confirm(ref, "geschlossen", "geschlossen"))
    p = R.choice([20, 30, 50, 70])
    user = R.choice(["Stell {r} auf {p} Prozent", "Fahr {r} auf {p} Prozent"]).format(
        r=ref.acc, p=p)
    return user, [action("cover.set_cover_position", [e], {"position": p})], \
        R.choice([f"{cap(ref.nom)} {sein(ref.plural)} jetzt auf {p} Prozent.", "Erledigt."])


def i_dnd(h, loc):
    """'Schalte Nicht stören am Echo ein' -> the Do-not-disturb switch the
    Alexa integration adds, not muting the speaker (v18 muted it)."""
    sws = [e for e in h.of("switch") if e.name.endswith(" Do not disturb")]
    if not sws:
        return None
    e = R.choice(sws)
    base = e.name[:-len(" Do not disturb")]
    dev = "am Echo" if len(sws) == 1 else f"am {base}"
    on = R.random() < 0.6
    if on:
        user = R.choice([f"Schalte Nicht stören {dev} ein", f"Aktiviere Nicht stören {dev}",
                         f"Mach Nicht stören {dev} an", f"Nicht stören {dev} an"]
                        + (["Aktiviere Nicht stören", "Bitte nicht stören"] if len(sws) == 1
                           else []))
        conf = R.choice([f"Nicht stören ist {dev} jetzt an.", "Nicht stören ist aktiviert.",
                         "Erledigt."])
    else:
        user = R.choice([f"Schalte Nicht stören {dev} aus", f"Deaktiviere Nicht stören {dev}",
                         f"Mach Nicht stören {dev} aus"])
        conf = R.choice([f"Nicht stören ist {dev} jetzt aus.", "Nicht stören ist aus.",
                         "Erledigt."])
    return user, [action(f"switch.turn_{'on' if on else 'off'}", [e])], conf


COMMANDS = [
    (i_light_onoff, 14), (i_light_room_phrase, 6), (i_light_brightness, 6),
    (i_light_color, 4), (i_switch, 6), (i_fan_pct, 1), (i_cover, 9),
    (i_climate, 7), (i_lock, 3), (i_alarm, 3), (i_media, 5), (i_vacuum, 3),
    (i_scene, 4), (i_all, 6), (i_awning, 2), (i_mower, 2), (i_valve, 1),
    (i_toggle, 2), (i_appliance, 3), (i_button, 2), (i_irrigation, 12), (i_irrigation_pair, 2),
    (i_heating_mode, 4), (i_fixture, 4), (i_dnd, 2),
]


def pick_command(h, loc):
    forced = FORCE.get("intent")
    for _ in range(30):
        fn = forced or R.choices([c[0] for c in COMMANDS], [c[1] for c in COMMANDS])[0]
        out = fn(h, loc)
        if out:
            return out
    return None


# Services that are only one branch of a broad intent (stopping a cover is 8 %
# of i_cover) get a case of their own, so every service gets the same share.
# v20 ignored "Schalte die Klimaanlage ein" and "Schalte den Urlaubsmodus ein".
SERVICE_CASES = [
    ("cover.stop_cover", i_cover), ("cover.set_cover_position", i_cover),
    ("media_player.turn_on", i_media), ("media_player.turn_off", i_media),
    ("media_player.volume_set", i_media),
    # v22: "Dreh den Fernseher auf" switched the TV on
    ("media_player.volume_up", i_media),
    ("vacuum.start", i_vacuum), ("vacuum.return_to_base", i_vacuum), ("vacuum.pause", i_vacuum),
    ("lawn_mower.dock", i_mower), ("lawn_mower.pause", i_mower),
    ("script.turn_on", i_scene),
    ("alarm_control_panel.alarm_arm_night", i_alarm), ("alarm_control_panel.alarm_disarm", i_alarm),
    ("input_boolean.turn_on", i_toggle), ("input_boolean.turn_off", i_toggle),
    ("climate.turn_on", i_climate), ("climate.turn_off", i_climate),
    ("lock.unlock", i_lock), ("valve.close_valve", i_valve),
]


def pick_service(h, loc):
    """A command of the intent FORCE["svc_intent"] that uses FORCE["svc"]."""
    for _ in range(60):
        out = FORCE["svc_intent"](h, loc)
        if out and len(out[1]) == 1 and out[1][0]["service"] == FORCE["svc"]:
            return out
    return None


# --------------------------------------------------------------------------
# sample categories
# --------------------------------------------------------------------------
def base_msgs(h, loc):
    return [{"role": "system", "content": h.system_prompt(loc)}]


def s_command(h, loc):
    out = pick_service(h, loc) if FORCE.get("svc") else pick_command(h, loc)
    if not out:
        return None
    user, actions, conf = out
    msgs = base_msgs(h, loc) + [{"role": "user", "content": voice(user)}]
    call, cid = tool_call("control", {"actions": actions})
    msgs += [call, tool_msg(cid, ok_result()),
             {"role": "assistant", "content": conf}]
    return msgs, {"cat": "command", "gold": [["control", {"actions": actions}]]}


def join_commands(a, b):
    """Two command intents -> one sentence 'X und y', or None."""
    if not a or not b or a[1] == b[1]:
        return None
    ids_a = {i for x in a[1] for i in x["entity_id"]}
    ids_b = {i for x in b[1] for i in x["entity_id"]}
    if ids_a & ids_b:
        return None
    ua = a[0].rstrip("?.!")
    ub = b[0].rstrip("?.!")
    if ub.startswith(("Kannst", "Würdest", "Ich ", "Bitte", "Es ist", "Hey", "Wir ")) or \
            ua.startswith(("Kannst", "Würdest", "Es ist")):
        return None
    # lowercase the leading verb of the second command ("... und mach ...")
    first = ub.split(" ", 1)
    if first[0] in ("Mach", "Schalte", "Schalt", "Stell", "Öffne", "Schließe", "Fahr",
                    "Dimme", "Starte", "Aktiviere", "Pausiere", "Spiel", "Setze",
                    "Setz", "Lass", "Färbe", "Schließ", "Sperre", "Verriegle",
                    "Entriegle", "Halte", "Stopp", "Stoppe", "Dreh", "Zieh", "Führe",
                    "Schick", "Deaktiviere", "Drück", "Löse", "Hol", "Bewässere"):
        ub = first[0].lower() + (" " + first[1] if len(first) > 1 else "")
    return f"{ua} und {ub}"


def s_compound(h, loc):
    a = pick_command(h, loc)
    b = pick_command(h, loc)
    user = join_commands(a, b)
    if not user:
        return None
    actions = a[1] + b[1]
    conf = R.choice(["Erledigt.", "Beides erledigt.",
                     f"{a[2].rstrip('.')} und {b[2][0].lower() + b[2][1:]}"
                     if a[2] != "Erledigt." and b[2] != "Erledigt." else "Erledigt."])
    msgs = base_msgs(h, loc) + [{"role": "user", "content": voice(user)}]
    call, cid = tool_call("control", {"actions": actions})
    msgs += [call, tool_msg(cid, ok_result()),
             {"role": "assistant", "content": conf}]
    return msgs, {"cat": "compound", "gold": [["control", {"actions": actions}]]}


def _state_word(e: Ent) -> str:
    d, s = e.domain, e.state
    if s == "unavailable":
        return "nicht erreichbar"
    if d in ("light", "switch", "fan", "input_boolean"):
        return "an" if s == "on" else "aus"
    if d == "cover":
        return "offen" if s == "open" else "geschlossen"
    if d == "lock":
        return "abgeschlossen" if s == "locked" else "nicht abgeschlossen"
    if d == "binary_sensor":
        return "offen" if s == "on" else "geschlossen"
    if d == "media_player":
        return {"playing": "spielt gerade", "paused": "pausiert",
                "off": "aus", "idle": "an, spielt aber nichts"}[s]
    return s


def presence_sensors(h):
    """One presence sensor per room (a second one makes the question unclear)."""
    out = [e for e in h.of("binary_sensor") if e.attrs.get("device_class")
           in ("occupancy", "presence") and e.area and e.state != "unavailable"]
    return [e for e in out if sum(x.area == e.area for x in out) == 1]


def s_question(h, loc):
    """State question -> get_state -> grounded German answer."""
    kinds = []
    temps = [e for e in h.of("sensor") if e.attrs.get("device_class") == "temperature"
             and e.label not in ("Außentemperatur", "Vorhersage")]
    if temps:
        kinds += ["temp"] * 2
    outs = [e for e in h.of("sensor") if e.label == "Außentemperatur"]
    if outs:
        kinds += ["outdoor"] * 2
    fcs = [e for e in h.of("sensor") if e.label == "Vorhersage"]
    if fcs:
        kinds += ["forecast"]
    if h.of("climate"):
        kinds += ["climate"] * 2
    kinds += ["onoff"] * 3
    if len(h.of("light")) >= 2:
        kinds += ["which_lights"] * 2
    if [e for e in h.of("binary_sensor") if e.attrs.get("device_class") == "window"]:
        kinds += ["windows"] * 2
    if len(h.of("cover")) >= 2:
        kinds += ["which_covers"] * 2
    if [e for e in h.of("binary_sensor") if e.attrs.get("device_class") == "door"]:
        kinds += ["door"] * 3
    if [e for e in h.of("sensor") if e.attrs.get("device_class") == "distance"]:
        kinds += ["car"] * 2
    if h.of("lock"):
        kinds += ["lock"] * 2
    if h.of("alarm_control_panel"):
        kinds += ["alarm"]
    if [e for e in h.of("media_player") if e.state == "playing"]:
        kinds += ["media"]
    if [e for e in h.of("sensor") if e.attrs.get("device_class") == "humidity"]:
        kinds += ["humidity"]
    if presence_sensors(h):
        kinds += ["presence"]
    if FORCE.get("qkind") == "humidity_spot":
        # v24 answered "Luftfeuchte am Rack" from the loggia: spot sensors
        # were one humidity sensor among several in 15% of the houses
        indoor = [r for r in h.rooms if r not in OUTDOOR]
        if not indoor:
            return None
        if not [e for e in h.of("sensor") if e.attrs.get("_spot")]:
            h.add_spot_humidity(R.choice(indoor))
        # v25 still took "Luftfeuchte am Rack" from "Loggia Luftfeuchte": more
        # spot sensors and room sensors named the same way, only the name tells
        for _ in range(R.choice([0, 1, 1, 2])):
            h.add_spot_humidity(R.choice(indoor))
        if FORCE.get("station"):
            if not h.add_weather_station():
                return None
        elif R.random() < 0.7:
            h.add_weather_station()
        for _ in range(R.choice([0, 1, 1, 2] if FORCE.get("station") else [0, 0, 1, 2])):
            h.add_device_humidity()
        for room in R.sample(h.rooms, min(len(h.rooms), R.choice([1, 1, 2]))):
            if [x for x in h.of("sensor", room) if x.attrs.get("device_class") == "humidity"]:
                continue
            name = R.choice([f"{room} Luftfeuchte", f"Luftfeuchtigkeit {room}",
                             f"{room} Humidity", f"{room} Feuchte"])
            if name not in h.used_names:
                h.add("sensor", room, "Luftfeuchtigkeit", "f", ["humidity", "luftfeuchte"],
                      name=name, state=str(R.randint(30, 95)),
                      attrs={"device_class": "humidity", "unit_of_measurement": "%"})
        if [e for e in h.of("sensor") if e.attrs.get("_spot")]:
            kinds += ["humidity_spot"]
    if [e for e in h.of("sensor") if e.attrs.get("device_class") == "power"]:
        kinds += ["power"]
    if [e for e in h.of("sensor") if e.attrs.get("device_class") in ("moisture", "battery")]:
        kinds += ["generic"] * 2
    if [e for e in h.of("sensor") if e.attrs.get("_robot")]:
        kinds += ["robot_battery"]
    kind = R.choice(kinds)
    # list questions read a whole domain by area (q_area, "*" = whole house)
    # instead of listing entity_ids: in a house with many covers the model
    # otherwise picks only some of them (v16: 2 of 8 covers)
    q_area, q_dom, q_dc = None, "light", None
    if FORCE.get("qkind"):
        if FORCE["qkind"] not in kinds:
            return None
        kind = FORCE["qkind"]
    must = []
    if kind == "outdoor":
        # every outdoor sensor counts; forecasts and felt temperature do not
        user = R.choice(["Wie warm ist es draußen?", "Wie kalt ist es draußen?",
                         "Wie ist die Außentemperatur?", "Wie viel Grad hat es draußen?",
                         "Welche Temperatur hat es draußen?"])
        vals = [de_num(float(e.state)) for e in outs]
        if len(outs) == 1:
            ans = R.choice([f"Draußen sind es {vals[0]} Grad.",
                            f"Die Außentemperatur liegt bei {vals[0]} Grad."])
        else:
            parts = [f"{o.name} {v} Grad" for o, v in zip(outs[1:], vals[1:])]
            ans = (f"{outs[0].name} misst {vals[0]} Grad, "
                   + (" und ".join(parts) if len(parts) < 3 else ", ".join(parts)) + ".")
        ids, must = outs, vals
    elif kind == "forecast":
        if h.of("weather"):
            return None       # the weather entity answers with condition and course
        when = R.choice(fcs).attrs["_when"]
        ids = [e for e in fcs if e.attrs["_when"] == when]
        vals = [de_num(float(e.state)) for e in ids]
        user = R.choice([f"Wie warm wird es {when}?", f"Wie viel Grad soll es {when} geben?",
                         f"Was sagt die Vorhersage für {when}?"])
        if len(ids) == 1:
            ans = R.choice([f"Laut Vorhersage werden es {when} {vals[0]} Grad.",
                            f"{cap(when)} sollen es laut Vorhersage {vals[0]} Grad werden."])
        else:
            ans = f"Für {when} meldet {ids[0].name} {vals[0]} Grad und {ids[1].name} {vals[1]} Grad."
        must = vals
    elif kind == "temp":
        e = R.choice(temps)
        val = de_num(float(e.state))
        twin = [x for x in temps if x is not e and x.area == e.area and x.label == "Temperatur"]
        if e.area is None or e.area in OUTDOOR or e.label != "Temperatur" or twin:
            # a sensor without area is not automatically outside, and a printer
            # bed or a freezer does not tell how warm the room is; with two room
            # sensors "Wie warm ist es im Gäste-WC?" has no single answer
            user = R.choice([f"Was zeigt {e.name}?", f"Wie viel Grad misst {e.name}?"])
            ans = f"{e.name} misst {val} Grad."
        else:
            prep = ROOM_BY_NAME[e.area][1]
            user = R.choice([f"Wie warm ist es {prep}?", f"Welche Temperatur hat es {prep}?",
                             f"Wie viel Grad sind es {prep}?", f"Temperatur {prep}?"])
            ans = R.choice([f"{cap(prep)} sind es {val} Grad.",
                            f"Die Temperatur {prep} liegt bei {val} Grad."])
        ids, must = [e], [val]
    elif kind in ("humidity", "humidity_spot"):
        cands = [e for e in h.of("sensor") if e.attrs.get("device_class") == "humidity"
                 and (kind == "humidity" or e.attrs.get("_spot")) and not e.attrs.get("_device")]
        station = [e for e in cands if e.attrs.get("_station")]
        if FORCE.get("station"):
            inner = [x for x in station if "_indoor_" in x.eid]
            e = R.choice(inner if inner and R.random() < 0.85 else station)
        elif station and kind == "humidity_spot" and R.random() < 0.7:
            # mostly the indoor sensor: its id only extends the outdoor one
            inner = [x for x in station if "_indoor_" in x.eid]
            e = R.choice(inner if inner and R.random() < 0.7 else station)
        else:
            e = R.choice(cands)
        prep = e.attrs.get("_spot") or (ROOM_BY_NAME[e.area][1] if e.area in ROOM_BY_NAME else "")
        if not e.attrs.get("_spot") and [x for x in h.of("sensor", e.area)
                                         if x.attrs.get("_spot")]:
            return None       # the room also holds a spot sensor: room words are unclear
        user = R.choice([f"Wie hoch ist die Luftfeuchtigkeit {prep}?",
                         f"Wie feucht ist es {prep}?", f"Wie hoch ist die Luftfeuchte {prep}?",
                         f"Luftfeuchtigkeit {prep}?", f"Wie viel Luftfeuchtigkeit ist {prep}?",
                         f"Was sagt die Luftfeuchte {prep}?"]).replace("  ", " ")
        ans = f"Die Luftfeuchtigkeit {prep} liegt bei {e.state} Prozent.".replace("  ", " ")
        ids, must = [e], [e.state]
    elif kind == "presence":
        e = R.choice(presence_sensors(h))
        prep = ROOM_BY_NAME[e.area][1] if e.area in ROOM_BY_NAME else f"im Bereich {e.area}"
        user = R.choice([f"Ist jemand {prep}?", f"Ist {prep} jemand?", f"Ist gerade jemand {prep}?",
                         f"Ist {prep} gerade jemand?", f"Hält sich jemand {prep} auf?",
                         f"Ist {prep} jemand anwesend?", f"Ist {prep} noch jemand?",
                         f"Sitzt jemand {prep}?"])
        if e.state == "on":
            ans = R.choice([f"Ja, {prep} ist gerade jemand.", f"Ja, {prep} ist jemand."])
            must = ["jemand"]
        else:
            ans = R.choice([f"Nein, {prep} ist gerade niemand.", f"Nein, {prep} ist niemand."])
            must = ["niemand"]
        ids = [e]
    elif kind == "generic":
        e = R.choice([e for e in h.of("sensor")
                      if e.attrs.get("device_class") in ("moisture", "battery")])
        if e.attrs["device_class"] == "moisture":
            plant = e.name.replace(" Bodenfeuchte", "")
            user = R.choice([f"Wie feucht ist die Erde bei den {plant}?",
                             f"Müssen die {plant} gegossen werden?",
                             f"Wie ist die Bodenfeuchte bei {plant}?"])
            ans = f"Die Bodenfeuchte bei {plant} liegt bei {e.state} Prozent."
        else:
            user = R.choice([f"Wie voll ist {e.name}?", f"Wie steht es um {e.name}?",
                             f"Was zeigt {e.name}?"])
            ans = f"{e.name} steht bei {e.state} Prozent."
        ids, must = [e], [e.state]
    elif kind == "robot_battery":
        # the robot itself only says docked or mowing; its battery is a sensor
        e = R.choice([e for e in h.of("sensor") if e.attrs.get("_robot")])
        robot = next(x for x in h.ents if x.eid == e.attrs["_robot"])
        word = "Mähroboter" if robot.domain == "lawn_mower" else "Saugroboter"
        dat, nom = R.choice([(f"von {robot.name}", robot.name), (f"vom {word}", f"der {word}")])
        user = R.choice([f"Wie voll ist der Akku {dat}?", f"Wie viel Akku hat {nom} noch?",
                         f"Wie ist der Akkustand {dat}?", f"Muss {nom} geladen werden?"])
        ans = f"Der Akku {dat} steht bei {e.state} Prozent."
        ids, must = [e], [e.state]
    elif kind == "power":
        e = R.choice([e for e in h.of("sensor") if e.attrs.get("device_class") == "power"])
        user = R.choice([f"Wie viel Strom verbraucht {e.name} gerade?",
                         f"Was zeigt {e.name} an?", f"Wie hoch ist {e.name}?"])
        val = de_num(float(e.state))
        ans = f"{e.name} zeigt gerade {val} Watt."
        ids, must = [e], [val]
    elif kind == "climate":
        e = R.choice(h.of("climate"))
        ref = ref_single(h, e)
        if R.random() < 0.5:
            user = R.choice([f"Auf wie viel Grad ist {ref.nom} eingestellt?",
                             f"Welche Solltemperatur hat {ref.nom}?"])
            val = de_num(e.attrs["temperature"])
            ans = f"{cap(ref.nom)} {sein(ref.plural)} auf {val} Grad eingestellt."
        else:
            if e.area:
                prep = ROOM_BY_NAME[e.area][1]
                user = R.choice([f"Wie warm ist es {prep}?", f"Wie viel Grad sind es {prep}?"])
                if [s for s in h.of("sensor", e.area)
                        if s.attrs.get("device_class") == "temperature"] \
                        or len(h.of("climate", e.area)) > 1:
                    return None   # ambiguous: sensor and thermostat in same room
            else:
                user = f"Welche Temperatur misst {ref.nom}?"
                prep = ""
            if "current_temperature" not in e.attrs:
                return None   # thermostat without its own sensor
            val = de_num(e.attrs["current_temperature"])
            ans = (f"{cap(prep)} sind es {val} Grad." if prep
                   else f"{cap(ref.nom)} misst {val} Grad.")
        ids, must = [e], [val]
    elif kind == "onoff":
        cands = h.of("light") + h.of("switch") + h.of("cover")
        if not cands:
            return None
        e = R.choice(cands)
        ref = ref_single(h, e)
        if e.domain == "cover":
            user, asked = R.choice([(f"Ist {ref.nom} offen?", "offen"),
                                    (f"Sind {ref.nom} unten?", "geschlossen")
                                    if ref.plural else
                                    (f"Ist {ref.nom} geschlossen?", "geschlossen"),
                                    (f"{sein(ref.plural).capitalize()} {ref.nom} zu?",
                                     "geschlossen")])
        else:
            user, asked = R.choice([(f"Ist {ref.nom} an?", "an"),
                                    (f"Ist {ref.nom} noch an?", "an"),
                                    (f"Ist {ref.nom} ausgeschaltet?", "aus"),
                                    (f"Ist {ref.nom} aus?", "aus")]) \
                if not ref.plural else R.choice([(f"Sind {ref.nom} an?", "an"),
                                                 (f"Sind {ref.nom} aus?", "aus")])
        word = _state_word(e)
        ans = f"{cap(ref.nom)} {sein(ref.plural)} {word}."
        if word in ("an", "aus", "offen", "geschlossen") and R.random() < 0.8:
            ans = ("Ja, " if word == asked else "Nein, ") + ref.nom + \
                f" {sein(ref.plural)} {word}."
        if e.domain == "light" and e.state == "on" and "brightness" in e.attrs and R.random() < 0.5:
            pct = round(e.attrs["brightness"] / 255 * 100)
            yes = {"an": "Ja, ", "aus": "Nein, "}[asked]
            ans = f"{yes}{ref.nom} {sein(ref.plural)} an, mit {pct} Prozent Helligkeit."
        ids, must = [e], [word]
    elif kind == "which_lights":
        room = None
        if R.random() < 0.4:
            rooms = [r for r in h.rooms if len(h.of("light", r)) >= 1]
            room = R.choice(rooms)
            ents = h.of("light", room)
            prep = ROOM_BY_NAME[room][1]
            user = R.choice([f"Welche Lichter sind {prep} an?", f"Brennt {prep} noch Licht?"])
        else:
            ents = h.of("light")
            user = R.choice(["Welche Lichter sind an?", "Brennt irgendwo noch Licht?",
                             "Sind noch Lampen an?", "Welche Lampen sind eingeschaltet?"])
        q_area = room or S.ALL_AREAS
        if any(e.state == "unavailable" for e in ents):
            return None
        on = [e for e in ents if e.state == "on"]
        if not on:
            ans = "Gerade ist kein Licht an." if not room else \
                f"{cap(ROOM_BY_NAME[room][1])} ist gerade kein Licht an."
            must = ["kein"]
        elif len(on) == 1:
            ans = f"Nur {on[0].name} ist an."
            must = [on[0].name]
        else:
            names = [e.name for e in on]
            ans = f"An sind: {', '.join(names[:-1])} und {names[-1]}."
            must = names
        ids = ents
    elif kind == "which_covers":
        room = None
        rooms = [r for r in h.rooms if len(h.of("cover", r)) >= 2]
        if rooms and R.random() < 0.35:
            room = R.choice(rooms)
            prep = ROOM_BY_NAME[room][1]
            user = R.choice([f"Welche Rollläden sind {prep} offen?",
                             f"Sind {prep} noch Rollläden offen?",
                             f"Welche Rollos sind {prep} oben?"])
        else:
            user = R.choice(["Welche Rollläden sind offen?", "Sind noch Rollläden offen?",
                             "Welche Rollos sind oben?", "Welche Rollläden sind noch auf?",
                             "Welche Rollläden sind geschlossen?", "Welche Rollos sind unten?"])
        ents = h.of("cover", room or "*")
        q_area, q_dom = room or S.ALL_AREAS, "cover"
        if any(e.state == "unavailable" for e in ents):
            return None
        want_open = not any(w in user for w in ("geschlossen", "unten"))
        hits = [e for e in ents if (e.state == "open") == want_open]
        word = "offen" if want_open else "geschlossen"
        where = f" {ROOM_BY_NAME[room][1]}" if room else ""
        if not hits:
            other = "geschlossen" if want_open else "offen"
            ans = R.choice([f"Alle Rollläden{where} sind {other}.",
                            f"Keiner{where} ist {word}, alle sind {other}."])
            must = [other]
        elif len(hits) == len(ents):
            ans = f"Alle Rollläden{where} sind {word}."
            must = [word]
        elif len(hits) == 1:
            ans = f"{cap(word)} ist nur {hits[0].name}."
            must = [hits[0].name]
        else:
            names = [e.name for e in hits]
            ans = f"{cap(word)} sind: {', '.join(names[:-1])} und {names[-1]}."
            must = names
        ids = ents
    elif kind == "windows":
        # only window sensors - presence and motion sensors are binary_sensors too
        ents = [e for e in h.of("binary_sensor")
                if e.attrs.get("device_class") == "window"]
        if not ents:
            return None
        user, yes_if_open = R.choice([("Sind alle Fenster zu?", False),
                                      ("Ist noch ein Fenster offen?", True),
                                      ("Welche Fenster sind offen?", None),
                                      ("Sind die Fenster geschlossen?", False)])
        opn = [e for e in ents if e.state == "on"]
        if not opn:
            ans = {True: "Nein, alle Fenster sind geschlossen.",
                   False: "Ja, alle Fenster sind geschlossen.",
                   None: "Alle Fenster sind geschlossen."}[yes_if_open]
            must = ["geschlossen"]
        else:
            names = [e.name for e in opn]
            ans = ("Offen ist: " + names[0] + "." if len(names) == 1 else
                   "Offen sind: " + ", ".join(names[:-1]) + " und " + names[-1] + ".")
            if yes_if_open is not None:
                ans = ("Ja. " if yes_if_open else "Nein. ") + ans
            must = names
        ids = ents
        q_area, q_dom, q_dc = S.ALL_AREAS, "binary_sensor", "window"
    elif kind == "door":
        # "Ist die Balkontür im Wohnzimmer offen?" -> that contact, not the front door
        doors = [e for e in h.of("binary_sensor") if e.attrs.get("device_class") == "door"]
        e = R.choice(doors)
        same = [d for d in doors if d.label == e.label]
        if e.area and (len(same) > 1 or R.random() < 0.5):
            what = f"die {e.label} {ROOM_BY_NAME[e.area][1]}"
        elif len(same) == 1:
            what = f"die {e.label}"
        else:
            return None
        if e.state == "unavailable":
            return None
        opn = e.state == "on"
        user, ask_open = R.choice([(f"Ist {what} offen?", True), (f"Ist {what} zu?", False),
                                   (f"Ist {what} geschlossen?", False),
                                   (f"Steht {what} offen?", True)])
        word = "offen" if opn else "geschlossen"
        ans = f"{'Ja' if opn == ask_open else 'Nein'}, {e.name} ist {word}."
        ids, must = [e], [word]
    elif kind == "car":
        rng = R.choice([e for e in h.of("sensor") if e.attrs.get("device_class") == "distance"])
        car = rng.name.rsplit(" ", 1)[0]
        art = next(a for c, a, _ in CARS if c == car)
        soc = next((e for e in h.of("sensor") if e.name == f"{car} Ladestand"), None)
        if soc is not None and R.random() < 0.45:
            e = soc
            user = R.choice([f"Welchen Ladestand hat {art} {car}?",
                             f"Wie voll ist {art} {car} geladen?",
                             f"Ist {art} {car} schon geladen?"])
            ans = f"{cap(art)} {car} ist zu {e.state} Prozent geladen."
        else:
            e = rng
            user = R.choice([f"Wie weit kommt {art} {car} noch?",
                             f"Wie viel Reichweite hat {art} {car} noch?",
                             f"Welche Reichweite hat {art} {car} noch?"])
            ans = f"{cap(art)} {car} kommt noch {e.state} Kilometer weit."
        ids, must = [e], [e.state]
    elif kind == "lock":
        e = R.choice(h.of("lock"))
        nom = f"{ART_NOM[e.gender]} {e.name}"
        user = R.choice([f"Ist {nom} abgeschlossen?", f"Ist {nom} zu?",
                         f"Hab ich {ART_ACC[e.gender]} {e.name} abgeschlossen?"])
        word = _state_word(e)
        ans = (f"Ja, {nom} ist abgeschlossen." if e.state == "locked"
               else f"Nein, {nom} ist nicht abgeschlossen.")
        ids, must = [e], [word]
    elif kind == "alarm":
        e = h.of("alarm_control_panel")[0]
        if e.state == "unavailable":
            return None   # unreachable devices: see _error_question
        user = R.choice(["Ist die Alarmanlage scharf?", "Ist die Alarmanlage an?",
                         "Welchen Status hat die Alarmanlage?"])
        txt = {"disarmed": "Die Alarmanlage ist unscharf.",
               "armed_away": "Die Alarmanlage ist scharf (abwesend).",
               "armed_home": "Die Alarmanlage ist im Modus Zuhause scharf.",
               "armed_night": "Die Alarmanlage ist im Nachtmodus scharf."}[e.state]
        ans, ids, must = txt, [e], ["unscharf" if e.state == "disarmed" else "scharf"]
    elif kind == "media":
        e = R.choice([e for e in h.of("media_player") if e.state == "playing"])
        user = R.choice([f"Was läuft gerade auf {e.name}?", f"Was spielt {e.name}?"])
        t = e.attrs.get("media_title", "")
        a = e.attrs.get("media_artist")
        ans = f"Auf {e.name} läuft gerade {t}" + (f" von {a}." if a else ".")
        ids, must = [e], [t]
    else:
        return None
    msgs = base_msgs(h, loc) + [{"role": "user", "content": voice(user)}]
    args = {"entity_ids": [e.eid for e in ids]}
    if q_area:
        args = {"domain": q_dom, "area": q_area}
        if q_dc:
            args["device_class"] = q_dc
        # the integration returns them in device-list order
        ids = sorted(ids, key=lambda e: S.sort_key((e.eid, e.name, e.area)))
    call, cid = tool_call("get_state", args)
    msgs += [call, tool_msg(cid, h.state_of(ids)),
             {"role": "assistant", "content": ans}]
    return msgs, {"cat": "question", "gold": [["get_state", args]],
                  "answer_contains": must}


COMPOUND_QKINDS = ["temp", "outdoor", "climate", "onoff", "which_lights", "which_covers",
                   "windows", "door", "lock", "alarm", "humidity", "car"]


def s_compound_question(h, loc):
    """Two questions in one sentence ("Welche Rollläden sind offen und wie
    warm ist es draußen?"): both are read and answered (v16 dropped the
    second part). Two entity_id lists go into one get_state call, a domain
    query and another question into two calls."""
    saved = FORCE.get("qkind")
    parts = []
    try:
        for k in R.sample(COMPOUND_QKINDS, len(COMPOUND_QKINDS)):
            if len(parts) == 2:
                break
            FORCE["qkind"] = k
            out = s_question(h, loc)
            if out:
                parts.append(out)
    finally:
        if saved is None:
            FORCE.pop("qkind", None)
        else:
            FORCE["qkind"] = saved
    if len(parts) < 2:
        return None
    (m1, meta1), (m2, meta2) = parts
    u1, c1, t1, a1 = m1[-4:]
    u2, c2, t2, a2 = m2[-4:]
    q1 = u1["content"].rstrip("?.! ")
    q2 = u2["content"].strip()
    for pre in ("Hey, ", "Okay, ", "Du, ", "Bitte "):
        q2 = q2.removeprefix(pre)
    q2 = q2[0].lower() + q2[1:]
    msgs = m1[:-4] + [{"role": "user", "content": f"{q1} und {q2}"}]
    g1, g2 = meta1["gold"][0][1], meta2["gold"][0][1]
    if list(g1) == ["entity_ids"] and list(g2) == ["entity_ids"]:
        ids = list(dict.fromkeys(g1["entity_ids"] + g2["entity_ids"]))
        rows = {r["entity_id"]: r for r in json.loads(t1["content"]) + json.loads(t2["content"])}
        args = {"entity_ids": ids}
        call, cid = tool_call("get_state", args)
        msgs += [call, tool_msg(cid, S.dumps([rows[i] for i in ids]))]
        gold = [["get_state", args]]
    else:
        msgs += [c1, t1, c2, t2]
        gold = [["get_state", g1], ["get_state", g2]]
    msgs += [{"role": "assistant", "content": f"{a1['content']} {a2['content']}"}]
    return msgs, {"cat": "compound", "gold": gold,
                  "answer_contains": meta1["answer_contains"] + meta2["answer_contains"]}


def s_appliance_question(h, loc):
    """'Ist der Trockner fertig?' -> the status sensor, not the power switch."""
    if not h.appliances:
        return None
    app, g, sensor, _power = R.choice(h.appliances)
    kind = sensor.attrs["_kind"]
    nom = f"{ART_NOM[g]} {app}"
    user = R.choice([f"Ist {nom} fertig?", f"Läuft {nom} noch?", f"Was macht {nom}?",
                     f"Ist {nom} schon durch?", f"Wie ist der Status von {ART_DAT[g]} {app}?"])
    phrase, key = APP_ANSWER[kind]
    ans = R.choice([f"{cap(nom)} {phrase}.", f"Laut Home Assistant {phrase.split()[0]} "
                    f"{nom} {' '.join(phrase.split()[1:])}.".replace("  ", " ")])
    msgs = base_msgs(h, loc) + [{"role": "user", "content": voice(user)}]
    args = {"entity_ids": [sensor.eid]}
    call, cid = tool_call("get_state", args)
    msgs += [call, tool_msg(cid, h.state_of([sensor])),
             {"role": "assistant", "content": ans}]
    return msgs, {"cat": "question", "gold": [["get_state", args]],
                  "answer_contains": [key]}


def s_relative_climate(h, loc):
    """'Mach es im Bad wärmer' -> get_state -> set_temperature target +/- 1."""
    ents = [e for e in h.of("climate") if e.area]
    if not ents:
        return None
    e = R.choice(ents)
    if len([x for x in h.of("climate", e.area)]) > 1:
        return None
    prep = ROOM_BY_NAME[e.area][1]
    up = R.random() < 0.6
    user = R.choice([f"Mach es {prep} etwas wärmer", f"Mir ist kalt {prep}",
                     f"Heizung {prep} ein Grad höher"] if up else
                    [f"Mach es {prep} etwas kühler", f"Es ist zu warm {prep}",
                     f"Heizung {prep} ein Grad runter"])
    new = e.attrs["temperature"] + (1 if up else -1)
    msgs = base_msgs(h, loc) + [{"role": "user", "content": voice(user)}]
    c1, id1 = tool_call("get_state", {"entity_ids": [e.eid]})
    acts = [action("climate.set_temperature", [e], {"temperature": new})]
    c2, id2 = tool_call("control", {"actions": acts})
    msgs += [c1, tool_msg(id1, h.state_of([e])), c2, tool_msg(id2, ok_result()),
             {"role": "assistant",
              "content": f"Ich habe die Heizung {prep} von {de_num(e.attrs['temperature'])} "
                         f"auf {de_num(new)} Grad gestellt."}]
    return msgs, {"cat": "relative", "gold": [["get_state", {"entity_ids": [e.eid]}],
                                              ["control", {"actions": acts}]]}


MISSING_TYPES = [
    # domain, phrase, "kein ...", rel. pronoun, verb on, verb off, "ein ...",
    # services (on, off), state words (on, off), label filter
    ("light", "das Licht", "kein Licht", "das", "an", "aus", "Licht",
     ("light.turn_on", "light.turn_off"), ("an", "aus"), None),
    ("light", "die Lampe", "keine Lampe", "die", "an", "aus", "Eine Lampe",
     ("light.turn_on", "light.turn_off"), ("an", "aus"), None),
    ("cover", "die Rollläden", "keine Rollläden", "die", "hoch", "runter", "Rollläden",
     ("cover.open_cover", "cover.close_cover"), ("offen", "geschlossen"), "plain"),
    ("climate", "die Heizung", "keine Heizung", "die", "an", "aus", "Eine Heizung",
     ("climate.turn_on", "climate.turn_off"), ("an", "aus"), None),
    ("media_player", "den Fernseher", "keinen Fernseher", "den", "an", "aus",
     "Einen Fernseher", ("media_player.turn_on", "media_player.turn_off"), ("an", "aus"),
     "Fernseher"),
    ("fan", "den Ventilator", "keinen Ventilator", "den", "an", "aus", "Einen Ventilator",
     ("fan.turn_on", "fan.turn_off"), ("an", "aus"), None),
]


def s_missing_type(h, loc):
    """Room exists, but has no device of the requested kind -> no tool call.
    If the kind exists in another room, name it instead of switching it."""
    mt = FORCE.get("mtype")
    dom, phrase, kein, rel, on, off, ein, svcs, words, filt = R.choice(
        [m for m in MISSING_TYPES if m[0] == mt] if mt not in (None, "other") else
        [m for m in MISSING_TYPES if m[0] != "media_player"] if mt == "other" else MISSING_TYPES)

    def match(e):
        if filt == "plain":
            return e.label not in NO_GROUP_COVERS
        return filt is None or e.label == filt

    ents = [e for e in h.of(dom) if match(e)]
    rooms = [r for r in h.rooms if not any(e.area == r for e in ents)]
    if not rooms:
        return None
    room = R.choice(rooms)
    prep = ROOM_BY_NAME[room][1]
    # the room often holds a same-domain device of another kind (speaker, voice
    # satellite); it is no TV and must not stand in for the room in the answer
    if dom == "media_player" and R.random() < 0.6 and \
            not any(e.area == room for e in h.of(dom)):
        if R.random() < 0.6:
            h.add_voice_media(room)
        else:
            mt = R.choice([t for t in TYPES["media_player"] if t[0] != "Fernseher"])
            h.add("media_player", room, mt[0], mt[1], mt[2], state=R.choice(["idle", "off"]))
    turn_on = R.random() < 0.5
    verb = on if turn_on else off
    user = R.choice([f"Mach {phrase} {prep} {verb}",
                     f"Schalte {phrase} {prep} {'ein' if turn_on else 'aus'}",
                     f"{cap(phrase.split()[1])} {prep} {verb}", f"Mach {prep} {phrase} {verb}"])
    others = [e for e in ents if e.area and e.area != room]
    # suggest the other device only if there are one or two candidates
    alt = R.choice(others) if 0 < len(others) <= 2 else None
    if alt is not None and R.random() < 0.8:
        oprep = ROOM_BY_NAME[alt.area][1]
        where = "" if alt.area in alt.name else f" {oprep}"
        ans = R.choice([f"{cap(prep)} gibt es {kein}. {ein} gibt es {oprep}: {alt.name}.",
                        f"{cap(prep)} finde ich {kein}. Meinst du {alt.name}{where}?",
                        f"{cap(prep)} habe ich {kein} in der Geräteliste. {oprep[0].upper() + oprep[1:]} gibt es {alt.name}."])
    else:
        alt = None
        ans = R.choice([f"{cap(prep)} finde ich {kein}, {rel} ich steuern kann.",
                        f"{cap(prep)} gibt es {kein} in der Geräteliste.",
                        f"Ich habe {prep} {kein} gefunden, {rel} ich schalten kann."])
    msgs = base_msgs(h, loc) + [{"role": "user", "content": voice(user)},
                                {"role": "assistant", "content": ans}]
    gold: list = []
    r = R.random()
    if alt is not None and r < 0.35:
        # user accepts the device in the other room -> now it is switched
        oprep = ROOM_BY_NAME[alt.area][1]
        where = "" if alt.area in alt.name else f" {oprep}"
        msgs.append({"role": "user", "content": voice(R.choice(
            [f"Dann {ART_ACC[alt.gender]} {oprep}", "Ja, den meine ich", "Okay, dann den",
             f"Ja, {alt.name}", f"Dann eben {oprep}"]))})
        act = [action(svcs[0] if turn_on else svcs[1], [alt])]
        call, cid = tool_call("control", {"actions": act})
        word = words[0] if turn_on else words[1]
        msgs += [call, tool_msg(cid, ok_result()),
                 {"role": "assistant", "content": R.choice(
                     [f"{alt.name}{where} ist jetzt {word}.",
                      f"Erledigt, {alt.name}{where} ist {word}."])}]
        gold = [["control", {"actions": act}]]
        cat = "followup"
    elif r < 0.7:
        # user insists on the room, sometimes twice -> still no invented action
        pushes = ["Doch, mach es an!", "Ja, schalte es an!", "Nee, das gibt es doch",
                  "Mach es trotzdem", f"Doch, {prep}!", f"Nein, ich meine {prep}",
                  "Nee ist es nicht?", "Doch, da ist eins", "Mach einfach"]
        refusals = [
            f"{cap(prep)} gibt es in deiner Geräteliste {kein}. Prüfe bitte, ob das Gerät für Assist freigegeben ist.",
            f"Ich sehe {prep} wirklich {kein}, {rel} ich steuern kann.",
            f"{cap(prep)} gibt es {kein} in meiner Geräteliste, deshalb kann ich dort nichts schalten."]
        p1, p2 = R.sample(pushes, 2)
        a1, a2 = R.sample(refusals, 2)
        msgs += [{"role": "user", "content": voice(p1)}, {"role": "assistant", "content": a1}]
        if R.random() < 0.45:
            msgs += [{"role": "user", "content": voice(p2)}, {"role": "assistant", "content": a2}]
        cat = "unknown"
    else:
        cat = "unknown"
    meta = {"cat": cat, "gold": gold}
    if cat == "followup":
        meta["gold_last"] = gold
    return msgs, meta


def s_unknown(h, loc):
    """User asks for a device or room that does not exist -> no tool call."""
    forced = FORCE.get("unknown")
    if not forced and R.random() < 0.45:
        return s_missing_type(h, loc)
    r = R.random()
    if forced:
        r = 0.0 if forced == "device" else 0.9
    if r < 0.5:
        dev, g = R.choice(UNKNOWN_DEVICES)
        labels = " ".join(f"{e.name} {e.label} {e.hidden}" for e in h.ents).lower()
        if dev.lower() in labels or (dev == "Rasenmäher" and h.of("lawn_mower")):
            return None
        acc = f"{ART_ACC[g]} {dev}"
        user = R.choice([f"Schalte {acc} ein", f"Mach {acc} an", f"Schalte {acc} aus",
                         f"Ist {ART_NOM[g]} {dev} an?", f"Starte {acc}"])
        ans = R.choice([f"Ein Gerät namens {dev} finde ich nicht in deinem Smart Home.",
                        f"Ich kenne kein Gerät {dev}. Das kann ich leider nicht steuern.",
                        f"{dev} gibt es in der Geräteliste nicht."])
    else:
        missing = [r_[0] for r_ in ROOMS if r_[0] not in h.rooms and r_[0] != "Badezimmer"
                   and not (r_[0] == "Bad" and "Badezimmer" in h.rooms)]
        room = R.choice(missing)
        prep = ROOM_BY_NAME[room][1]
        what = R.choice([("das Licht", "kein Licht", "das", "an", "aus"),
                         ("die Rollläden", "keine Rollläden", "die", "hoch", "zu"),
                         ("die Heizung", "keine Heizung", "die", "an", "aus")])
        user = R.choice([f"Mach {what[0]} {prep} {what[3]}",
                         f"Mach {what[0]} {prep} {what[4]}",
                         f"{cap(what[0].split()[1])} {prep} {what[4]}"])
        ans = R.choice([f"{cap(prep)} finde ich {what[1]}, {what[2]} ich steuern kann.",
                        f"Ich habe {prep} {what[1]} in der Geräteliste gefunden."])
    msgs = base_msgs(h, loc) + [{"role": "user", "content": voice(user)},
                                {"role": "assistant", "content": ans}]
    return msgs, {"cat": "unknown", "gold": []}


CHAT = [
    (["Danke", "Danke dir", "Vielen Dank", "Super, danke"],
     ["Gern geschehen.", "Gerne.", "Kein Problem."]),
    (["Hallo", "Hi", "Guten Morgen", "Guten Abend"],
     ["Hallo, wie kann ich helfen?", "Hallo. Was soll ich tun?"]),
    (["Was kannst du?", "Wobei kannst du mir helfen?", "Was kannst du alles steuern?"],
     ["Ich kann Lichter, Rollläden, Heizungen und weitere Geräte in deinem Zuhause steuern "
      "und dir sagen, welchen Zustand sie haben oder welche Werte die Sensoren messen. "
      "Außerdem spiele ich Musik, stelle Timer, führe deine Listen, sage dir Uhrzeit "
      "und Wetter und mache Durchsagen.",
      "Ich steuere deine Geräte, spiele Musik, stelle Timer, setze Dinge auf deine "
      "Einkaufsliste, sage dir Uhrzeit und Wetter und mache Durchsagen im Haus."]),
    (["Wer bist du?"], ["Ich bin dein Sprachassistent für das Smart Home."]),
    (["Erzähl mir einen Witz"],
     ["Warum hat die Lampe keine Freunde? Sie ist immer so schnell ausgebrannt.",
      "Was sagt der Rollladen zum Fenster? Ich hab dich im Blick."]),
    (["Wie wird das Wetter morgen?"],
     ["Eine Wettervorhersage habe ich leider nicht. Ich kann dir aber sagen, was deine "
      "Sensoren gerade messen."]),
    (["Gute Nacht"], ["Gute Nacht. Soll ich noch etwas ausschalten?", "Gute Nacht."]),
    # HassNevermind: nothing to do. "Doch nicht" is not here: after an action
    # it takes the action back (turn_undo), and the history may end in one
    (["Vergiss es", "Abbrechen", "Schon gut", "Nichts", "Egal", "Ach, nichts",
      "Hat sich erledigt", "Vergiss es einfach", "Nein, nichts",
      "Ich habe nichts gesagt", "Schon okay", "Nee, lass mal"],
     ["Okay.", "Alles klar.", "Okay, dann nicht."]),
]


def s_chat(h, loc):
    users, answers = R.choice(CHAT)
    if users[0] == "Wie wird das Wetter morgen?" and (
            h.of("weather") or any(e.label == "Vorhersage" for e in h.of("sensor"))):
        return None
    msgs = base_msgs(h, loc) + [{"role": "user", "content": voice(R.choice(users))},
                                {"role": "assistant", "content": R.choice(answers)}]
    return msgs, {"cat": "chat", "gold": []}


# The voice device woke up by mistake (wake word heard in a conversation, on
# TV) or speech-to-text made up a sentence from noise: the text is not meant
# for the assistant. Nothing is switched and nothing is said (empty answer,
# the integration then stays silent). v19 answered "Okay." and once played
# media for "Untertitel im Auftrag des ZDF".
NOISE_TALK = [
    "und dann hat sie gesagt, dass sie morgen nicht kommt", "Ja, genau, das meine ich ja",
    "Das war echt lecker gestern", "Ich weiß nicht, ob wir das schaffen",
    "weil der Bus wieder Verspätung hatte", "Wir müssen noch einkaufen gehen, glaube ich",
    "Hast du das gesehen?", "Echt jetzt?", "Das ist doch Quatsch",
    "Ich ruf dich später zurück", "Wo hast du meinen Schlüssel hingelegt?",
    "Der Film war ziemlich langweilig", "Mama, wann gibt es Essen?",
    "Und was hat der Arzt gesagt?",
    "Ich hab heute keine Lust zu kochen", "Genau, und dann sind wir nach Hause gefahren", "Moment, ich bin gleich bei dir",
    "Gestern war das Licht im Flur die ganze Nacht an", "Die Heizung bei Oma ist kaputt",
    "Wir sollten mal einen neuen Fernseher kaufen", "Der Rollladen klemmt schon wieder, sagt Papa",
    "Ich finde, die Musik von gestern war besser", "Das Wetter soll ja am Wochenende schön werden",
    "Hat Tim schon angerufen?", "Ich glaube, er kommt erst um acht", "Das kostet doch viel zu viel",
    "Schatz, hast du die Post reingeholt?", "Nee, das passt schon so", "Ach komm, echt?",
    "Wie war die Arbeit heute?", "Ich muss morgen früh raus", "Das ist ja unglaublich",
    "Und dann, und dann ist er einfach gegangen", "Ich hab dir doch gesagt, dass das nicht geht", "Der Hund muss noch raus",
    "In der Küche riecht es irgendwie komisch", "Hast du die Spülmaschine schon ausgeräumt?",
    "Heute Abend kommt Fußball", "Die Kinder schlafen endlich", "Na, wie geht's dir?",
    # v21: more talk, so the case keeps its full share without repeats
    "Hast du schon mit deiner Schwester telefoniert?", "Der Nachbar hat schon wieder geparkt, wo er nicht darf",
    "Ich hab vergessen, Milch zu kaufen", "Morgen muss ich zum Zahnarzt",
    "Weißt du noch, wie das Restaurant hieß?", "Die Katze sitzt schon wieder auf dem Sofa",
    "Ich glaube, das Paket kommt erst am Montag", "Wann fängt eigentlich das Konzert an?",
    "Die Präsentation lief richtig gut", "Ich bin total müde heute",
    "Der Kuchen ist im Ofen ganz schön aufgegangen", "Wir waren am Wochenende im Zoo",
    "Hat Lisa sich schon gemeldet?", "Das Auto muss nächste Woche in die Werkstatt",
    "Die Waschmaschine war gestern ziemlich laut", "Ich hab das Buch fast durch",
    "Kommst du heute später nach Hause?", "Opa hat gestern Geburtstag gehabt",
    "Das Spiel ist unentschieden ausgegangen", "Ich finde die neue Serie echt spannend",
    "Wo waren wir stehen geblieben?", "Der Zug ist ausgefallen, also bin ich gelaufen",
    "Das Licht im Treppenhaus war gestern wieder kaputt", "Die Heizung im Büro funktioniert nicht richtig, sagt mein Chef",
    "Die Musik im Laden war furchtbar", "Wir könnten im Sommer nach Italien fahren",
    "Ich hab heute Mittag Nudeln gegessen", "Der Hausmeister kommt am Donnerstag",
    "Mein Handy ist gleich leer", "Erzähl mal, wie war der Urlaub?",
    "Das ist ja eine tolle Idee", "Keine Ahnung, frag deinen Vater",
    "Der Kleine hat heute im Kindergarten gemalt", "Es hat die ganze Nacht geregnet",
    "Ich muss noch die Steuererklärung machen", "Der Rasen müsste mal wieder gemäht werden, meint Oma",
    "Die Pizza von gestern war besser", "Wir sollten mehr Sport machen",
    "Ich hab die Rechnung schon bezahlt", "Das klingt nach einem guten Plan",
    "Nein, ich hab keine Zeit am Samstag", "Ich hab gehört, die Bäckerei macht zu",
    "Die Nachbarn feiern heute wieder", "Er hat gesagt, er ruft morgen an",
    "Der Film fängt um acht an, glaube ich", "Das ist mir egal, entscheide du",
    "Hast du gesehen, wie viel Schnee draußen liegt?", "Die Fenster müssten mal geputzt werden",
    "Das neue Sofa kommt erst im März",
    "Sie hat die Prüfung bestanden", "Was gibt es heute zum Abendessen?",
    "Der Fernseher bei Oma ist viel zu laut eingestellt", "Ich hab den Schlüssel im Auto liegen lassen",
    "Wir brauchen noch Geschenkpapier", "Das hat ewig gedauert beim Arzt",
    "Der Hund hat die ganze Nacht gebellt", "Kannst du dir das vorstellen?",
    "Das erzähl ich dir später", "Die Kinder streiten schon wieder",
    "Puh, war das ein langer Tag", "Ich glaub, ich werd krank",
    "Gestern hat der Rollladen im Schlafzimmer so gequietscht", "Die Lampe im Flur hat Oma ausgesucht",
]
NOISE_ASR = [
    "Untertitel im Auftrag des ZDF, 2017", "Untertitel der Amara.org-Community",
    "Untertitelung des ZDF für funk, 2017", "Vielen Dank fürs Zuschauen!",
    "Danke fürs Zuschauen und bis zum nächsten Mal", "Bis zum nächsten Mal.",
    "Copyright WDR 2021", "SWR 2020", "Untertitel: ARD Text im Auftrag von Funk",
    "[Musik]", "*Musik*", "(Musik)", "[Applaus]", "(Lachen)", "...", ".", "Hm", "Hmm",
    "Äh", "Ähm", "Mhm", "Okay okay", "Hä?", "Was?", "Ja", "Nein nein", "Ach so",
    "Und", "Also", "Tja", "Na ja", "Oh", "Hallo? Hallo?", "Ich danke Ihnen.",
    "Abonniert den Kanal!", "Das war's für heute.", "Amen.", "Tschüss, bis dann",
    # v21: more of what Whisper writes for music, TV and silence
    "Untertitel im Auftrag des ZDF, 2020", "Untertitel im Auftrag des ZDF, 2021",
    "Untertitelung im Auftrag des ZDF, 2018", "Untertitel von Stephanie Geiges",
    "Untertitel: Michael Wenzel", "Copyright WDR 2019", "Copyright WDR 2020",
    "Untertitel: BR 2018", "NDR 2019", "Mit freundlicher Unterstützung von",
    "Vielen Dank.", "Danke schön.", "Danke für Ihre Aufmerksamkeit.", "Bis bald!",
    "Wir sehen uns im nächsten Video.", "Lasst gerne ein Like da.",
    "Das war's von mir.", "Ciao!", "Tschau.", "Gute Nacht.",
    "[Musik spielt]", "[Lachen]", "[Gelächter]", "(Musik spielt)", "(Applaus)", "[Stille]",
    "[unverständlich]", "(unverständlich)", "♪ ♪ ♪", "♪", "*Applaus*", "*lacht*",
    "Mmh", "Hm hm", "Äh ja", "Ähm ja", "Ja ja", "Ne", "Na", "Hä", "Oh je", "Ups",
    "Okay", "Gut", "Genau", "Na gut", "So so", "Ach", "Aha", "Mhm, ja",
    "Ja, ja, ja", "Nee", "Oh Mann", "Boah", "Hallo?", "Wie?",
    "Untertitel der Amara.org-Community 2019", "ZDF 2017", "© BR 2021",
]


def s_noise(h, loc):
    """Text that is not addressed to the assistant -> no tool, empty answer.
    Music of the voice device may be playing: it is not touched."""
    kind = FORCE.get("noise")
    if kind == "mix":
        kind = R.choice(["asr", "talk"])
    users = NOISE_ASR if kind == "asr" else NOISE_TALK
    sat = h.sat_player
    # v22 stopped the music on "[Stille]": a case of its own with music playing
    if sat is not None and sat.state != "unavailable" and \
            (FORCE.get("playing") or R.random() < 0.4):
        title, artist = R.choice([("Yellow", "Coldplay"), ("Atemlos", "Helene Fischer"),
                                  ("Bohemian Rhapsody", "Queen")])
        sat.state = "playing"
        sat.attrs.update(media_title=title, media_artist=artist)
    msgs = base_msgs(h, loc) + [{"role": "user", "content": noise_text(users)},
                                {"role": "assistant", "content": ""}]
    return msgs, {"cat": "chat", "gold": [], "no_history": R.random() < 0.6}


def noise_text(users=None):
    """A noise sentence as Whisper writes it: punctuation and case vary, but
    no wake word, "bitte" or "mal" -- those belong to commands."""
    users = users or R.choice([NOISE_TALK, NOISE_ASR])
    text = R.choice(users)
    if users is NOISE_TALK and R.random() < 0.3:
        # talk to someone else in the room, by name or pet name
        text = R.choice(["Schatz, ", "Du, ", "Mama, ", "Papa, ", "Also, ", "Ach, ", "Weißt du, ",
                         "Tim, ", "Anna, ", "Hör mal, ", "Ey, ", "Oma, "]) + \
            (text[0].lower() + text[1:] if not text[1:2].isupper() else text)
    elif users is NOISE_ASR and R.random() < 0.3:
        # Whisper strings several fragments together
        text = text + " " + R.choice(NOISE_ASR)
    if text.startswith(("[", "(", "*", ".", "♪")):
        return text
    r = R.random()
    if r < 0.3:
        return text.rstrip("?.!")
    if r < 0.4:
        return text.rstrip("?.!").lower()
    return text


def music_on(h):
    """The speaker of the voice device plays music (if there is one)."""
    sat = h.sat_player
    if sat is not None and sat.state != "unavailable":
        title, artist = R.choice([("Yellow", "Coldplay"), ("Atemlos", "Helene Fischer"),
                                  ("Bohemian Rhapsody", "Queen"), ("Hello", "Adele")])
        sat.state = "playing"
        sat.attrs.update(media_title=title, media_artist=artist)


# Contrast to the noise cases: v20 learned silence too broadly and ignored
# "Schalte den Urlaubsmodus ein" or "Stopp" while music played. The same
# conversation holds background talk (silent) and a real command (acted on).
def s_noise_command(h, loc):
    """Noise (empty answer) before or after a real command in one conversation."""
    if R.random() < 0.5:
        music_on(h)
    out = s_command(h, loc)
    if not out:
        return None
    msgs, meta = out
    noise = [{"role": "user", "content": noise_text()}, {"role": "assistant", "content": ""}]
    # half after the command: v33-v35 played music for "[Musik]" and muted a
    # player for talk that followed a command
    if R.random() < 0.5:
        return msgs[:1] + noise + msgs[1:], meta
    return msgs + noise, {"cat": "chat", "gold": []}


def s_command_playing(h, loc):
    """A command while the voice device plays music: music is no reason to be silent."""
    music_on(h)
    return s_command(h, loc)


# Addressed to the assistant but not understandable: an incomplete command, a
# lone word or a vague question. Nothing is switched or read; the answer asks
# back. v19 turned a light ring blue for "Blau" and read one heating for
# "Wie ist der Status?".
UNCLEAR_ASK = ["Das habe ich nicht verstanden. Was soll ich tun?",
               "Entschuldigung, das habe ich nicht verstanden. Was soll ich machen?",
               "Was genau soll ich machen?", "Wie bitte? Was soll ich tun?",
               "Das habe ich nicht ganz verstanden. Kannst du das noch mal sagen?"]
UNCLEAR_DEVICE = ["Welches Gerät meinst du?", "Was genau soll ich schalten?",
                  "Welches Gerät soll ich steuern?"]


def s_unclear(h, loc):
    """Unclear request without history -> no tool, a question back."""
    k = FORCE.get("unclear") or R.choice(["fragment", "word", "vague"])
    if k == "fragment":
        user = R.choice(["Mach mal", "Schalt mal den", "Kannst du mal", "Kannst du bitte die",
                         "Mach das", "Mach das bitte", "Stell das auf", "Schalt den äh",
                         "Mach mal das Ding da an", "Mach das Dings aus", "Mach die äh",
                         "Kannst du das mal machen?", "Schalte bitte", "Stell mal",
                         "Mach mal das da", "Mach es an", "Mach es aus", "Dreh das mal",
                         "Kannst du die da mal ausmachen?", "Mach mal das Teil an"])
        ans = R.choice(UNCLEAR_DEVICE if R.random() < 0.5 else UNCLEAR_ASK)
    elif k == "word":
        r = R.random()
        if r < 0.3:
            c = R.choice(list(COLORS))
            user = R.choice([cap(c), f"{cap(c)} bitte", f"In {c}"])
            ans = R.choice([f"Was soll ich auf {c} stellen?", f"Was soll {c} leuchten?",
                            f"Welche Lampe soll ich {c} machen?"])
        elif r < 0.55:
            n = R.choice([10, 20, 30, 40, 50, 60, 70, 80])
            unit = R.choice(["Prozent", "Grad"]) if n <= 30 else "Prozent"
            user = R.choice([f"{n} {unit}", f"Auf {n} {unit}", f"{n}"])
            ans = R.choice([f"Was soll ich auf {n} {unit} stellen?", "Welches Gerät meinst du?"]) \
                if user != f"{n}" else R.choice(UNCLEAR_ASK)
        elif r < 0.8:
            room = R.choice(h.rooms)
            prep = ROOM_BY_NAME[room][1] if room in ROOM_BY_NAME else f"im Bereich {room}"
            user = R.choice([room, f"{cap(prep)}", f"{room} bitte"])
            ans = R.choice([f"Was soll ich {prep} machen?", f"Was soll ich {prep} tun?"])
        else:
            user = R.choice(["Hoch", "Runter", "Mehr", "Weniger", "Andersrum", "Noch mal",
                             "Schneller", "Heller", "Wärmer"])
            ans = R.choice(UNCLEAR_DEVICE + UNCLEAR_ASK[:2])
    else:
        user = R.choice(["Wie ist der Status?", "Status", "Was ist der Stand?", "Wie sieht's aus?",
                         "Und jetzt?", "Was ist damit?", "Ist das an?", "Wie viel ist es?",
                         "Wie hoch ist der Wert?", "Ist es offen?", "Läuft das noch?"])
        ans = R.choice(["Wovon möchtest du den Status wissen?", "Welches Gerät meinst du?",
                        "Wonach fragst du genau? Nenn mir bitte das Gerät oder den Raum.",
                        "Was genau möchtest du wissen?"])
    msgs = base_msgs(h, loc) + [{"role": "user", "content": voice(user)},
                                {"role": "assistant", "content": ans}]
    return msgs, {"cat": "unknown", "gold": [], "no_history": True}


PLURAL_WORDS = {"Lichter", "Lampen", "Rollläden", "Rolläden", "Jalousien", "Rollos", "Spots",
                "Strahler", "Leuchten", "Heizungen", "Steckdosen"}


def is_plural_name(name: str) -> bool:
    """'Alle Lichter', 'Spots Wohnzimmer' take a plural verb."""
    words = name.split()
    return bool(words) and (words[0].lower() == "alle" or any(w in PLURAL_WORDS for w in words))


def ist(name: str) -> str:
    return "sind" if is_plural_name(name) else "ist"


def _unreachable(name):
    pl = is_plural_name(name)
    return R.choice([f"Das hat leider nicht funktioniert. {name} {'reagieren' if pl else 'reagiert'} gerade nicht.",
                     f"Leider ist ein Fehler aufgetreten: {name} {ist(name)} nicht erreichbar.",
                     f"{name} {ist(name)} gerade nicht erreichbar, deshalb konnte ich den Befehl nicht ausführen."])


def _single_command(h, loc):
    """A command intent that targets exactly one entity."""
    for _ in range(10):
        out = pick_command(h, loc)
        if out and len(out[1]) == 1 and len(out[1][0]["entity_id"]) == 1:
            return out
    return None


def s_error(h, loc):
    """The device does not respond: the answer reports it, never success."""
    r = R.random()
    if r < 0.3:
        return _error_partial(h, loc)
    if r < 0.45:
        return _error_question(h, loc)
    if R.random() < 0.35:
        out = _error_room(h, loc)
        if out:
            return out
    return s_error_single(h, loc, r)


def s_error_single(h, loc, r=None):
    """One device does not respond; sometimes a retry or a doubt follows."""
    if r is None:
        r = R.uniform(0.45, 1.0)
    out = _single_command(h, loc) if r < 0.65 else pick_command(h, loc)
    if not out:
        return None
    user, actions, _ = out
    eid = actions[0]["entity_id"][0]
    name = next(e.name for e in h.ents if e.eid == eid)
    err = R.choice([f"Entity {eid} is unavailable",
                    f"Timeout while calling {actions[0]['service']} for {eid}",
                    f"{eid}: device did not respond"])
    msgs = base_msgs(h, loc) + [{"role": "user", "content": voice(user)}]
    call, cid = tool_call("control", {"actions": actions})
    msgs += [call, tool_msg(cid, S.control_result([err])),
             {"role": "assistant", "content": _unreachable(name)}]
    meta = {"cat": "error", "gold": [["control", {"actions": actions}]]}
    if r >= 0.65 or len(actions) != 1:
        return msgs, meta
    # second turn after the failure: retry or doubt, the device is still down
    if R.random() < 0.5:
        msgs.append({"role": "user", "content": voice(R.choice(
            ["Versuch es nochmal", "Nochmal bitte", "Probier es noch einmal",
             "Mach es nochmal"]))})
        call, cid = tool_call("control", {"actions": actions})
        msgs += [call, tool_msg(cid, S.control_result([err])),
                 {"role": "assistant", "content": R.choice([
                     f"{name} {ist(name)} immer noch nicht erreichbar. Prüfe bitte, ob das Gerät Strom und Verbindung hat.",
                     f"Auch der zweite Versuch hat nicht funktioniert, {name} "
                     f"{'reagieren' if is_plural_name(name) else 'reagiert'} nicht."])}]
        meta.update(cat="followup", gold_last=[["control", {"actions": actions}]])
    else:
        onoff = actions[0]["service"].endswith(("turn_on", "open_cover", "open_valve"))
        msgs.append({"role": "user", "content": voice(R.choice(
            ["Ist es jetzt an?", "Nee, ist es nicht?", "Hat es geklappt?", "Und, ist es an?"]
            if onoff else ["Hat es geklappt?", "Und, hat es funktioniert?", "Stimmt das?"]))})
        e = next(x for x in h.ents if x.eid == eid)
        args = {"entity_ids": [eid]}
        call, cid = tool_call("get_state", args)
        msgs += [call, tool_msg(cid, S.dumps([S.format_state(eid, e.name, "unavailable", {})])),
                 {"role": "assistant", "content": R.choice([
                     f"Nein. {name} {ist(name)} nicht erreichbar, deshalb konnte ich es nicht schalten.",
                     f"Laut Home Assistant {ist(name)} {name} gerade nicht erreichbar. Geschaltet wurde nichts."])}]
        meta.update(cat="followup", gold_last=[["get_state", args]])
    return msgs, meta


def _error_room(h, loc):
    """Some lights of a room are unreachable, the others work. Questions and
    commands about the room report both groups by name."""
    rooms = [r for r in h.rooms if len([e for e in h.of("light", r)
                                         if e.label != "__group__"]) >= 2]
    if not rooms:
        return None
    # rooms with a light named like the room are the hard case ("Küche" is
    # down, "Küche Links" is not), so they come up more often
    named_rooms = [r for r in rooms if any(e.name == r for e in h.of("light", r))]
    # forced variant: question about a room whose light named like the room is
    # down next to others ("Küche" and "Deckenstern" down, "Küche Links" off);
    # the model tended to drop the room-named light from the answer
    named_q = FORCE.get("eroom") == "named_q"
    if named_q and not named_rooms:
        return None
    room = R.choice(named_rooms) if named_rooms and (named_q or R.random() < 0.6) else R.choice(rooms)
    ents = [e for e in h.of("light", room) if e.label != "__group__"]
    k = len(ents) if R.random() < 0.15 else R.randint(1, len(ents) - 1)
    down = R.sample(ents, k)
    named = [e for e in ents if e.name == room]
    if named and named[0] not in down and (named_q or R.random() < 0.6):
        down[0] = named[0]
    for e in down:
        e.state, e.attrs = "unavailable", {}
    up = [e for e in ents if e not in down]
    prep = ROOM_BY_NAME[room][1]
    ids = [e.eid for e in ents]
    nd = _names(h, [e.eid for e in down])
    down_txt = f"{nd} {sein(len(down) > 1)} gerade nicht erreichbar."
    msgs = base_msgs(h, loc)
    if named_q or R.random() < 0.5:
        # question
        user, kind = R.choice([(f"Ist das Licht {prep} an?", "yn"),
                               (f"Brennt {prep} noch Licht?", "yn"),
                               (f"Welche Lichter sind {prep} an?", "which"),
                               (f"Sind die Lampen {prep} aus?", "yn_off")])
        on = [e for e in up if e.state == "on"]
        off = [e for e in up if e.state != "on"]
        parts = []
        if on:
            parts.append(f"{_names(h, [e.eid for e in on])} {sein(len(on) > 1)} an.")
        if off and (not on or R.random() < 0.5):
            parts.append(f"{_names(h, [e.eid for e in off])} {sein(len(off) > 1)} aus.")
        if not up:
            ans = f"{cap(down_txt)} Ob dort Licht brennt, kann ich deshalb nicht sagen."
        else:
            if kind == "yn":
                parts[0] = ("Ja, " if on else "Nein, ") + parts[0]
            elif kind == "yn_off":
                # same wording as the "an?" question, only the yes/no flips;
                # a separate phrase made the model mix up both questions
                parts[0] = ("Nein, " if on else "Ja, ") + parts[0]
            ans = " ".join(parts) + " " + down_txt
        args = {"domain": "light", "area": room, "entity_ids": ids}
        call, cid = tool_call("get_state", args)
        msgs += [{"role": "user", "content": voice(user)}, call,
                 tool_msg(cid, h.state_of(ents)), {"role": "assistant", "content": ans}]
        return msgs, {"cat": "error", "gold": [["get_state", args]]}
    # command for the whole room: the reachable lights switch
    on_cmd = R.random() < 0.5
    svc = "light.turn_on" if on_cmd else "light.turn_off"
    user = R.choice([f"Mach das Licht {prep} an", f"Licht {prep} an",
                     f"Schalte das Licht {prep} ein"] if on_cmd else
                    [f"Mach das Licht {prep} aus", f"Licht {prep} aus",
                     f"Schalte das Licht {prep} aus"])
    actions = [action(svc, ents, area=room)]
    done = [e.eid for e in up]
    word = "eingeschaltet" if on_cmd else "ausgeschaltet"
    if up:
        did = _names(h, done)
        ans = R.choice([
            f"Ich habe {did} {word}. {down_txt}",
            f"Das hat nur teilweise geklappt: {did} {sein(len(up) > 1)} {'an' if on_cmd else 'aus'}, aber {nd} {sein(len(down) > 1)} gerade nicht erreichbar.",
            f"{down_txt} Den Rest habe ich {word}: {did}.",
        ])
    else:
        ans = f"{down_txt} Deshalb konnte ich das Licht {prep} nicht schalten."
    call, cid = tool_call("control", {"actions": actions})
    msgs += [{"role": "user", "content": voice(user)}, call,
             tool_msg(cid, S.control_result(
                 [f"Entity {', '.join(e.eid for e in down)} is unavailable"], done)),
             {"role": "assistant", "content": ans}]
    return msgs, {"cat": "error", "gold": [["control", {"actions": actions}]]}


def _named_room_light(h, loc):
    """A light carries the room's name ("Küche") next to other lights there.
    "das Licht in der Küche" means all lights of the room; only the bare name
    ("Mach Küche an") means that single lamp."""
    rooms = [r for r in h.rooms
             if any(e.name == r for e in h.of("light", r))
             and len([e for e in h.of("light", r) if e.label != "__group__"]) >= 2]
    if not rooms:
        return None
    room = R.choice(rooms)
    ents = [e for e in h.of("light", room) if e.label != "__group__"]
    named = next(e for e in ents if e.name == room)
    prep = ROOM_BY_NAME[room][1]
    msgs = base_msgs(h, loc)
    r = R.random()
    if r < 0.3:
        user, kind = R.choice([(f"Ist das Licht {prep} an?", "yn"),
                               (f"Brennt {prep} Licht?", "yn"),
                               (f"Ist {prep} noch Licht an?", "yn"),
                               (f"Welche Lichter sind {prep} an?", "which")])
        on = [e for e in ents if e.state == "on"]
        off = [e for e in ents if e.state != "on"]
        if on:
            ans = f"{_names(h, [e.eid for e in on])} {sein(len(on) > 1)} an."
            if off and R.random() < 0.6:
                ans += f" {_names(h, [e.eid for e in off])} {sein(len(off) > 1)} aus."
            if kind == "yn":
                ans = "Ja, " + ans
        elif kind == "yn":
            ans = R.choice([f"Nein, {_names(h, [e.eid for e in off])} {sein(len(off) > 1)} aus.",
                            f"Nein, {prep} ist kein Licht an."])
        else:
            ans = f"{cap(prep)} ist gerade kein Licht an."
        args = {"domain": "light", "area": room, "entity_ids": [e.eid for e in ents]}
        call, cid = tool_call("get_state", args)
        msgs += [{"role": "user", "content": voice(user)}, call,
                 tool_msg(cid, h.state_of(ents)), {"role": "assistant", "content": ans}]
        must = [e.name for e in on] if on else ["nein" if kind == "yn" else "kein"]
        return msgs, {"cat": "question", "gold": [["get_state", args]],
                      "answer_contains": must}
    on_cmd = R.random() < 0.5
    svc = "light.turn_on" if on_cmd else "light.turn_off"
    adj, part = ("an", "eingeschaltet") if on_cmd else ("aus", "ausgeschaltet")
    if r < 0.8:
        # the room: every light in it
        user = R.choice([f"Mach das Licht {prep} an", f"Schalte das Licht {prep} ein",
                         f"Licht {prep} an", f"Mach {prep} das Licht an",
                         f"Kannst du das Licht {prep} einschalten?"] if on_cmd else
                        [f"Mach das Licht {prep} aus", f"Schalte das Licht {prep} aus",
                         f"Licht {prep} aus", f"Mach {prep} das Licht aus",
                         f"Kannst du das Licht {prep} ausmachen?"])
        targets = Ref(f"das Licht {prep}", f"das Licht {prep}", False, ents, room)
        conf = confirm(targets, adj, part)
    else:
        # the bare name: only the lamp called like the room
        user = R.choice([f"Mach {room} an", f"Schalte {room} ein", f"{room} an",
                         f"Schalte die Lampe {room} ein"] if on_cmd else
                        [f"Mach {room} aus", f"Schalte {room} aus", f"{room} aus",
                         f"Schalte die Lampe {room} aus"])
        targets = [named]
        conf = confirm(Ref(room, room, False, targets), adj, part)
    actions = [action(svc, targets)]
    call, cid = tool_call("control", {"actions": actions})
    msgs += [{"role": "user", "content": voice(user)}, call,
             tool_msg(cid, ok_result()), {"role": "assistant", "content": conf}]
    return msgs, {"cat": "command", "gold": [["control", {"actions": actions}]]}


def s_no_areas(h, loc):
    """Home Assistant without any areas: a room cannot be resolved. The model
    says so and explains how to set up areas; device names and "alle
    Lichter" keep working."""
    lights = h.of("light")
    rooms = [r for r in h.rooms if h.of("light", r) or h.of("cover", r, plain=True)]
    if len(lights) < 2 or not rooms:
        return None
    room = R.choice(rooms)
    prep = ROOM_BY_NAME[room][1]
    kind = "light" if h.of("light", room) and (not h.of("cover", room, plain=True)
                                              or R.random() < 0.7) else "cover"
    named = [e for e in h.of(kind, room, plain=kind == "cover")
             if room.lower() in e.name.lower()]
    for e in h.ents:
        e.area = None
    msgs = base_msgs(h, None)
    r = R.random()
    if r < 0.6:
        if kind == "light":
            user = R.choice([f"Mach das Licht {prep} an", f"Licht {prep} aus",
                             f"Ist das Licht {prep} an?", f"Welche Lichter sind {prep} an?",
                             f"Schalte das Licht {prep} ein", f"Mach {prep} das Licht aus"])
            what = "Lichter"
        else:
            user = R.choice([f"Mach die Rollläden {prep} runter", f"Rollläden {prep} hoch",
                             f"Sind die Rollläden {prep} zu?", f"Schließe die Rollläden {prep}"])
            what = "Rollläden"
        ans = R.choice([
            f"In deinem Home Assistant sind keine Bereiche eingerichtet, deshalb weiß ich nicht, "
            f"welche {what} {prep} sind. Lege bitte in den Einstellungen unter „Bereiche, Labels "
            f"und Zonen“ die Räume an und ordne die Geräte zu.",
            f"Ich kann {prep} nichts zuordnen, weil in Home Assistant keine Bereiche angelegt "
            f"sind. Richte bitte in den Einstellungen unter „Bereiche, Labels und Zonen“ die "
            f"Räume ein und weise die Geräte zu."])
        if named:
            ans += f" Bis dahin kannst du ein Gerät auch beim Namen nennen, zum Beispiel „{named[0].name}“."
        msgs += [{"role": "user", "content": voice(user)}, {"role": "assistant", "content": ans}]
        return msgs, {"cat": "unknown", "gold": [], "no_history": True}
    on = R.random() < 0.5
    svc = "light.turn_on" if on else "light.turn_off"
    adj, part = ("an", "eingeschaltet") if on else ("aus", "ausgeschaltet")
    if r < 0.85 or h.group("light") is not None:
        # a device named directly still works
        e = R.choice(lights)
        user = R.choice([f"Schalte {e.name} ein", f"Mach {e.name} an", f"{e.name} an"] if on
                        else [f"Schalte {e.name} aus", f"Mach {e.name} aus", f"{e.name} aus"])
        actions = [action(svc, [e])]
        conf = R.choice([f"{e.name} ist jetzt {adj}.", f"Ich habe {e.name} {part}."])
    else:
        # the whole house needs no areas
        user = R.choice(["Mach alle Lichter an", "Schalte alle Lampen ein"] if on
                        else ["Mach alle Lichter aus", "Licht überall aus"])
        actions = [action(svc, lights, area=S.ALL_AREAS)]
        conf = f"Alle Lichter sind {adj}."
    call, cid = tool_call("control", {"actions": actions})
    msgs += [{"role": "user", "content": voice(user)}, call, tool_msg(cid, ok_result()),
             {"role": "assistant", "content": conf}]
    return msgs, {"cat": "command", "gold": [["control", {"actions": actions}]],
                  "no_history": True}


def partial_answer(h, ok_actions, failed_name, conf=None):
    """Both outcomes, always: what worked and what did not."""
    if any(len(a["entity_id"]) > 3 for a in ok_actions):
        # long lists: the normal confirmation ("Alle Lichter sind an.") is clearer
        if conf and conf != "Erledigt.":
            return R.choice([f"{conf} {failed_name} {ist(failed_name)} aber gerade nicht erreichbar.",
                             f"{failed_name} {ist(failed_name)} gerade nicht erreichbar. Sonst gilt: {conf}"])
        n = sum(len(a["entity_id"]) for a in ok_actions)
        svc = ok_actions[0]["service"].split(".", 1)[1]
        did = f"{n} Geräte {PARTICIPLE.get(svc, 'geschaltet')}"
    else:
        did = describe_all(h, ok_actions)
    v = ist(failed_name)
    return R.choice([
        f"Ich habe {did}. {failed_name} {v} aber gerade nicht erreichbar.",
        f"Das hat nur teilweise geklappt: Ich habe {did}, aber {failed_name} {v} gerade nicht erreichbar.",
        f"{failed_name} {v} gerade nicht erreichbar. Den Rest habe ich erledigt: {did}.",
    ])


def _error_partial(h, loc):
    """Two commands, one device is down: report both outcomes."""
    a = _single_command(h, loc)
    b = pick_command(h, loc)
    user = join_commands(a, b)
    if not user:
        return None
    eid = a[1][0]["entity_id"][0]
    name = next(e.name for e in h.ents if e.eid == eid)
    actions = a[1] + b[1]
    done = [i for x in b[1] for i in x["entity_id"]]
    ans = partial_answer(h, b[1], name, b[2])
    msgs = base_msgs(h, loc) + [{"role": "user", "content": voice(user)}]
    call, cid = tool_call("control", {"actions": actions})
    msgs += [call, tool_msg(cid, S.control_result([f"Entity {eid} is unavailable"], done)),
             {"role": "assistant", "content": ans}]
    return msgs, {"cat": "error", "gold": [["control", {"actions": actions}]]}


def _error_question(h, loc):
    """State question about a device that is unavailable."""
    ents = [e for e in h.ents if e.domain in ("light", "switch", "cover", "lock",
                                               "media_player", "climate", "fan")
            and e.label != "__group__"]
    if not ents:
        return None
    e = R.choice(ents)
    user = R.choice([f"Ist {e.name} an?", f"Wie ist der Status von {e.name}?",
                     f"Was macht {e.name}?", f"Ist {e.name} eingeschaltet?"])
    args = {"entity_ids": [e.eid]}
    msgs = base_msgs(h, loc) + [{"role": "user", "content": voice(user)}]
    call, cid = tool_call("get_state", args)
    msgs += [call, tool_msg(cid, S.dumps([S.format_state(e.eid, e.name, "unavailable", {})])),
             {"role": "assistant", "content": R.choice([
                 f"{e.name} {ist(e.name)} gerade nicht erreichbar, deshalb kenne ich den aktuellen Zustand nicht.",
                 f"Das kann ich nicht sagen: {e.name} {ist(e.name)} gerade nicht erreichbar."])}]
    return msgs, {"cat": "error", "gold": [["get_state", args]]}


def s_followup(h, loc):
    """Two-turn: command, then 'und wieder aus' / other room / brighter."""
    rooms = [r for r in h.rooms if h.of("light", r)]
    if len(rooms) < 2:
        return None
    r1, r2 = R.sample(rooms, 2)
    e1, e2 = h.of("light", r1), h.of("light", r2)
    p1, p2 = ROOM_BY_NAME[r1][1], ROOM_BY_NAME[r2][1]
    msgs = base_msgs(h, loc) + [{"role": "user",
                                 "content": voice(R.choice([f"Mach das Licht {p1} an",
                                                            f"Licht {p1} an"]))}]
    a1 = [action("light.turn_on", e1, area=r1)]
    c, cid = tool_call("control", {"actions": a1})
    msgs += [c, tool_msg(cid, ok_result()),
             {"role": "assistant", "content": f"Das Licht {p1} ist an."}]
    k = R.random()
    if k < 0.15:
        # user doubts the result -> check the real state instead of guessing
        u2 = R.choice(["Nee, ist es nicht", "Ist es wirklich an?", "Stimmt das?",
                       "Bei mir ist es noch dunkel"])
        really_on = R.random() < 0.5
        for e in e1:
            e.state = "on" if really_on else "off"
        msgs.append({"role": "user", "content": voice(u2)})
        q = {"domain": "light", "area": r1, "entity_ids": [e.eid for e in e1]}
        c2, cid2 = tool_call("get_state", q)
        ans = (f"Laut Home Assistant ist das Licht {p1} an." if really_on else
               f"Laut Home Assistant ist das Licht {p1} noch aus. Soll ich es erneut einschalten?")
        if u2 == "Ist es wirklich an?":
            ans = ("Ja. " if really_on else "Nein. ") + ans
        msgs += [c2, tool_msg(cid2, h.state_of(e1)), {"role": "assistant", "content": ans}]
        return msgs, {"cat": "followup",
                      "gold_last": [["get_state", q]],
                      "gold": [["control", {"actions": a1}]]}
    if k < 0.4:
        u2, a2, ans = R.choice(["Und wieder aus", "Mach es wieder aus", "Doch wieder aus"]), \
            [action("light.turn_off", e1, area=r1)], f"Das Licht {p1} ist wieder aus."
    elif k < 0.72:
        u2, a2, ans = R.choice([f"Und {p2}?", f"{cap(p2)} auch", f"Und {p2} bitte auch"]), \
            [action("light.turn_on", e2, area=r2)], f"Das Licht {p2} ist auch an."
    else:
        u2, a2, ans = R.choice(["Etwas dunkler", "Ein bisschen heller", "Auf 30 Prozent"]), \
            None, None
        if "dunkler" in u2:
            a2 = [action("light.turn_on", e1, {"brightness_step_pct": -20}, area=r1)]
            ans = f"Das Licht {p1} ist jetzt dunkler."
        elif "heller" in u2:
            a2 = [action("light.turn_on", e1, {"brightness_step_pct": 20}, area=r1)]
            ans = f"Das Licht {p1} ist jetzt heller."
        else:
            a2 = [action("light.turn_on", e1, {"brightness_pct": 30}, area=r1)]
            ans = f"Das Licht {p1} ist jetzt auf 30 Prozent."
    msgs.append({"role": "user", "content": voice(u2)})
    c2, cid2 = tool_call("control", {"actions": a2})
    msgs += [c2, tool_msg(cid2, ok_result()), {"role": "assistant", "content": ans}]
    return msgs, {"cat": "followup", "gold_last": [["control", {"actions": a2}]],
                  "gold": [["control", {"actions": a1}]]}


# --------------------------------------------------------------------------
# multi-turn conversations: later turns refer to earlier ones
# --------------------------------------------------------------------------
INVERSE = {"turn_on": "turn_off", "turn_off": "turn_on", "open_cover": "close_cover",
           "close_cover": "open_cover", "lock": "unlock", "unlock": "lock",
           "media_play": "media_pause", "media_pause": "media_play",
           "open_valve": "close_valve", "close_valve": "open_valve",
           "start": "return_to_base", "start_mowing": "dock"}
PARTICIPLE = {"turn_on": "eingeschaltet", "turn_off": "ausgeschaltet",
              "open_cover": "geöffnet", "close_cover": "geschlossen",
              "stop_cover": "angehalten", "lock": "abgeschlossen", "unlock": "aufgeschlossen",
              "media_play": "fortgesetzt", "media_pause": "pausiert", "media_stop": "gestoppt",
              "media_next_track": "zum nächsten Titel geschaltet",
              "media_previous_track": "zum vorherigen Titel geschaltet",
              "volume_up": "lauter gestellt", "volume_down": "leiser gestellt",
              "start": "gestartet", "pause": "pausiert", "return_to_base": "zur Ladestation geschickt",
              "start_mowing": "gestartet", "dock": "zur Ladestation geschickt",
              "open_valve": "geöffnet", "close_valve": "geschlossen", "press": "ausgelöst",
              "alarm_arm_home": "scharf geschaltet", "alarm_arm_away": "scharf geschaltet",
              "alarm_arm_night": "im Nachtmodus scharf geschaltet",
              "alarm_disarm": "unscharf geschaltet"}
DOMAIN_NOUN = {"light": ("Welches Licht", "Welche Lampen"),
               "cover": ("Welchen Rollladen", "Welche Rollläden"),
               "climate": ("Welche Heizung", "Welche Heizungen"),
               "switch": ("Welches Gerät", "Welche Geräte"),
               "media_player": ("Welchen Lautsprecher", "Welche Geräte"),
               "fan": ("Welchen Ventilator", "Welche Ventilatoren")}


def apply_actions(h, actions):
    """Change the simulated states, so later questions see the result."""
    by_id = {e.eid: e for e in h.ents}
    for a in actions:
        dom, svc = a["service"].split(".", 1)
        data = a.get("data") or {}
        for eid in a["entity_id"]:
            e = by_id.get(eid)
            if e is None or e.state == "unavailable":
                continue
            if svc == "turn_on":
                e.state = "on" if dom not in ("media_player", "climate") else (
                    "idle" if dom == "media_player" else "heat")
                if dom == "light":
                    b = e.attrs.get("brightness", 180)
                    if "brightness_pct" in data:
                        b = round(data["brightness_pct"] * 2.55)
                    elif "brightness_step_pct" in data:
                        b = max(3, min(255, b + round(data["brightness_step_pct"] * 2.55)))
                    e.attrs["brightness"] = b
            elif svc == "turn_off":
                e.state = "off"
                e.attrs.pop("brightness", None)
            elif svc in ("open_cover", "close_cover", "set_cover_position"):
                pos = data.get("position", 100 if svc == "open_cover" else 0)
                e.state = "open" if pos > 0 else "closed"
                e.attrs["current_position"] = pos
            elif svc == "set_temperature":
                e.attrs["temperature"] = data.get("temperature")
            elif svc in ("lock", "unlock"):
                e.state = "locked" if svc == "lock" else "unlocked"
            elif svc in ("media_play", "media_pause", "media_stop"):
                e.state = {"media_play": "playing", "media_pause": "paused",
                           "media_stop": "idle"}[svc]
            elif svc in ("start", "start_mowing"):
                e.state = "cleaning" if dom == "vacuum" else "mowing"
            elif svc in ("return_to_base", "dock"):
                e.state = "returning"
            elif svc in ("open_valve", "close_valve"):
                e.state = "open" if svc == "open_valve" else "closed"
            elif svc == "set_percentage":
                e.state = "on"
                e.attrs["percentage"] = data.get("percentage")


def _names(h, ids):
    by_id = {e.eid: e.name for e in h.ents}
    ns = [by_id[i] for i in ids]
    return ns[0] if len(ns) == 1 else ", ".join(ns[:-1]) + " und " + ns[-1]


def describe(h, a, by_name=False):
    """'Flur Deckenlicht eingeschaltet' for one action."""
    dom, svc = a["service"].split(".", 1)
    data = a.get("data") or {}
    if a.get("area") == S.ALL_AREAS and not by_name:
        who = "alle Lichter"
    elif a.get("area") and not by_name:
        who = f"das Licht {ROOM_BY_NAME[a['area']][1]}"
    else:
        who = _names(h, a["entity_id"])
    for hook in DESCRIBE_HOOKS:
        text = hook(h, a, who)
        if text:
            return text
    if "brightness_pct" in data:
        return f"{who} auf {data['brightness_pct']} Prozent gestellt"
    if "brightness_step_pct" in data:
        return f"{who} {'heller' if data['brightness_step_pct'] > 0 else 'dunkler'} gemacht"
    if "color_name" in data or "color_temp_kelvin" in data:
        return f"bei {who} die Farbe geändert"
    if svc == "set_temperature":
        return f"{who} auf {de_num(data['temperature'])} Grad gestellt"
    if svc == "set_cover_position":
        return f"{who} auf {data['position']} Prozent gefahren"
    if svc in ("set_percentage",) or "percentage" in data:
        return f"{who} auf {data.get('percentage')} Prozent gestellt"
    if svc == "volume_set":
        return f"bei {who} die Lautstärke auf {round(data['volume_level'] * 100)} Prozent gestellt"
    if dom == "scene":
        return f"die Szene {who} aktiviert"
    if dom == "script":
        return f"{who} gestartet"
    return f"{who} {PARTICIPLE.get(svc, 'geschaltet')}"


def merge_actions(actions):
    """Consecutive list items for the same list become one action, so the
    answer says 'Milch und Eier auf die Einkaufsliste gesetzt'."""
    out = []
    for a in actions:
        prev = out[-1] if out else None
        if prev and a["service"].startswith("todo.") and prev["service"] == a["service"] \
                and prev["entity_id"] == a["entity_id"] and "item" in (a.get("data") or {}):
            prev["data"]["items"] = prev["data"].get("items", [prev["data"]["item"]]) + [a["data"]["item"]]
            continue
        out.append({**a, "data": dict(a.get("data") or {})} if a.get("data") else dict(a))
    return out


def describe_all(h, actions):
    """'X eingeschaltet, Y gestellt und Z gesetzt' for several actions."""
    parts = [describe(h, a) for a in merge_actions(actions)]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " und " + parts[-1]


class Conv:
    """Builds one conversation turn by turn and tracks what really happened."""

    def __init__(self, h, loc):
        self.h, self.loc = h, loc
        self.msgs = base_msgs(h, loc)
        self.done: list[dict] = []        # successful actions, in order
        self.last: list[dict] | None = None
        self.gold_last: list = []

    def user(self, text):
        self.msgs.append({"role": "user", "content": voice(text)})

    def control(self, actions, answer, errors=None, done=None):
        call, cid = tool_call("control", {"actions": actions})
        result = S.control_result(errors, done) if errors else ok_result(actions)
        self.msgs += [call, tool_msg(cid, result),
                      {"role": "assistant", "content": answer}]
        ok = [a for a in actions if not errors or
              all(i in (done or []) for i in a["entity_id"])]
        apply_actions(self.h, ok)
        self.done += ok
        self.last = ok or None
        self.gold_last = [["control", {"actions": actions}]]

    def get_state(self, ents, answer, area=None):
        args = {"entity_ids": [e.eid for e in ents]}
        if area is not None:
            args = {"domain": "light", "area": area, **args}
        call, cid = tool_call("get_state", args)
        self.msgs += [call, tool_msg(cid, self.h.state_of(ents)),
                      {"role": "assistant", "content": answer}]
        self.gold_last = [["get_state", args]]

    def say(self, answer):
        self.msgs.append({"role": "assistant", "content": answer})
        self.gold_last = []


def turn_command(c):
    out = pick_command(c.h, c.loc)
    if not out:
        return False
    user, actions, conf = out
    c.user(user)
    c.control(actions, conf)
    return True


def turn_question(c):
    out = s_question(c.h, c.loc)
    if not out:
        return False
    msgs = out[0][1:]
    # s_question answers from the attributes; after a failure earlier in the
    # conversation the entity may be unreachable, which it does not handle
    if any(m["role"] == "tool" and '"state": "unavailable"' in m["content"] for m in msgs):
        return False
    c.msgs += msgs
    c.gold_last = out[1]["gold"]
    return True


def turn_chat(c):
    users, answers = R.choice(CHAT[:4])
    c.user(R.choice(users))
    c.say(R.choice(answers))
    return True


def turn_error(c):
    out = _single_command(c.h, c.loc)
    if not out:
        return False
    if R.random() < 0.4:
        # partial success inside a conversation: the done part counts as done
        b = pick_command(c.h, c.loc)
        user = join_commands(out, b) if b else None
        eid = out[1][0]["entity_id"][0]
        if user and eid not in [i for x in b[1] for i in x["entity_id"]]:
            e = next(x for x in c.h.ents if x.eid == eid)
            e.state = "unavailable"
            done = [i for x in b[1] for i in x["entity_id"]]
            c.user(user)
            c.control(out[1] + b[1], partial_answer(c.h, b[1], e.name, b[2]),
                      errors=[f"Entity {eid} is unavailable"], done=done)
            return True
    user, actions, _ = out
    eid = actions[0]["entity_id"][0]
    e = next(x for x in c.h.ents if x.eid == eid)
    e.state = "unavailable"
    c.user(user)
    c.control(actions, _unreachable(e.name), errors=[f"Entity {eid} is unavailable"])
    c.last = None
    return True


def turn_unknown(c):
    out = s_missing_type(c.h, c.loc) if R.random() < 0.5 else s_unknown(c.h, c.loc)
    if not out or len(out[0]) != 3:      # only the single-turn variant here
        return False
    c.msgs += out[0][1:]
    c.gold_last = []
    return True


def turn_which(c):
    """'Welches Licht hast du ausgeschaltet?' -> answered from the history."""
    if not c.last:
        return False
    a = c.last[-1]
    dom, svc = a["service"].split(".", 1)
    ids = a["entity_id"]
    if dom in DOMAIN_NOUN and svc in PARTICIPLE and not a.get("data"):
        sg, pl = DOMAIN_NOUN[dom]
        q = (pl if len(ids) > 1 else sg) + f" hast du {PARTICIPLE[svc]}?"
        user = R.choice([q, q, "Was hast du gerade gemacht?", "Welches Gerät war das?"])
    else:
        user = R.choice(["Was hast du gerade gemacht?", "Was genau hast du gemacht?"])
    c.user(user)
    # the lamps an area stood for are known from "done" in the tool result
    parts = [describe(c.h, x, by_name=True) for x in merge_actions(c.last)]
    c.say(R.choice(["Ich habe ", "Gerade habe ich "]) + " und ".join(parts) + ".")
    return True


def turn_summary(c):
    """'Was hast du alles gemacht?' over the whole conversation."""
    if len(c.done) < 2:
        return False
    # "Welche Heizungen hast du verstellt?" after Bad + "Und in der Küche
    # auch": every action on that device type, not only the last one (v13
    # named only the kitchen)
    by_dom = {}
    for x in c.done:
        by_dom.setdefault(x["service"].split(".")[0], []).append(x)
    multi = [d for d, xs in by_dom.items() if len(xs) >= 2 and d in SUMMARY_ASK]
    if multi and R.random() < 0.6:
        d = R.choice(multi)
        c.user(R.choice(SUMMARY_ASK[d]))
        parts = [describe(c.h, x) for x in merge_actions(by_dom[d])]
    else:
        c.user(R.choice(["Was hast du alles gemacht?", "Was hast du bisher geschaltet?",
                         "Fass mal zusammen, was du gemacht hast"]))
        parts = [describe(c.h, x) for x in merge_actions(c.done)]
    c.say("Ich habe " + (", ".join(parts[:-1]) + " und " if len(parts) > 1 else "")
          + parts[-1] + ".")
    return True


SUMMARY_ASK = {
    "climate": ["Welche Heizungen hast du verstellt?", "Welche Thermostate hast du geändert?",
                "Was hast du an den Heizungen geändert?", "Welche Heizungen hast du eingestellt?"],
    "light": ["Welche Lichter hast du geschaltet?", "Welche Lampen hast du geschaltet?",
              "Was hast du an den Lichtern gemacht?"],
    "cover": ["Welche Rollläden hast du bewegt?", "Welche Rollos hast du gefahren?",
              "Was hast du an den Rollläden gemacht?"],
}


def turn_undo(c):
    if not c.last:
        return False
    inv = []
    for a in c.last:
        dom, svc = a["service"].split(".", 1)
        if svc not in INVERSE or a.get("data"):
            return False
        inv.append({"service": f"{dom}.{INVERSE[svc]}",
                    **({"area": a["area"]} if "area" in a else {}),
                    "entity_id": a["entity_id"]})
    c.user(R.choice(["Mach das rückgängig", "Doch nicht", "Und wieder zurück",
                     "Nimm das zurück"] +
                    (["Und wieder aus", "Mach es wieder aus"]
                     if inv[0]["service"].endswith("turn_off") else []) +
                    (["Und wieder an"] if inv[0]["service"].endswith("turn_on") else [])))
    c.control(inv, "Okay, ich habe " + describe_all(c.h, inv) + ".")
    return True


def turn_correct(c):
    """'Nein, ich meinte das im Schlafzimmer' -> undo + the right device."""
    if not c.last or len(c.last) != 1:
        return False
    a = c.last[0]
    dom, svc = a["service"].split(".", 1)
    if svc not in ("turn_on", "turn_off", "open_cover", "close_cover") or a.get("data") \
            or dom not in ("light", "cover", "switch"):
        return False
    # undo everything the last action switched, not only its first entity
    cur_ids = list(a["entity_id"])
    cur_areas = {e.area for e in c.h.ents if e.eid in cur_ids}
    others = [e for e in c.h.of(dom, plain=dom == "cover")
              if e.area and e.area not in cur_areas and e.state != "unavailable"]
    if not others:
        return False
    o = R.choice(others)
    prep = ROOM_BY_NAME[o.area][1]
    if R.random() < 0.6:
        # "ich meinte im Esszimmer": every device of that kind in the room
        c.user(R.choice([f"Nein, ich meinte {prep}", f"Falsch, {prep}",
                         f"Nein, {prep}", f"Ich meinte {prep}"]))
        new_ids = [e.eid for e in c.h.of(dom, o.area, plain=dom == "cover")
                   if e.state != "unavailable"]
        by_room = len(new_ids) == len(c.h.of(dom, o.area, plain=dom == "cover"))
    else:
        c.user(R.choice([f"Nicht das, sondern {o.name}", f"Ich meinte {o.name}"]))
        new_ids = [o.eid]
        by_room = False
    undo = {"service": f"{dom}.{INVERSE[svc]}", "entity_id": cur_ids}
    if "area" in a:
        undo = {"service": undo["service"], "area": a["area"], "entity_id": cur_ids}
    new = {"service": a["service"], "entity_id": new_ids}
    if dom in S.AREA_DOMAINS and by_room:
        new = {"service": a["service"], "area": o.area, "entity_id": new_ids}
    acts = [undo, new]
    c.control(acts, f"Okay, ich habe {describe(c.h, acts[0])} und {describe(c.h, acts[1])}.")
    return True


def turn_correct_recap(c):
    """Correction followed by "Was hast du alles gemacht?": the recap lists
    exactly the executed actions (v14 invented "Esszimmer ausgeschaltet")."""
    if not turn_correct(c):
        return False
    if R.random() < 0.7:
        return turn_summary(c)
    return turn_which(c)


def turn_also(c):
    """'Im Bad auch' -> same service on the same device type in another room."""
    if not c.last or len(c.last) != 1:
        return False
    a = c.last[0]
    dom = a["service"].split(".")[0]
    if dom not in ("light", "cover", "climate"):
        return False
    first = next(e for e in c.h.ents if e.eid == a["entity_id"][0])
    rooms = [r for r in c.h.rooms if r != first.area and
             [e for e in c.h.of(dom, r, plain=dom == "cover") if e.state != "unavailable"]]
    if not rooms:
        return False
    r = R.choice(rooms)
    prep = ROOM_BY_NAME[r][1]
    ents = [e for e in c.h.of(dom, r, plain=dom == "cover") if e.state != "unavailable"]
    c.user(R.choice([f"Und {prep} auch", f"{cap(prep)} auch", f"Das gleiche {prep}"]))
    act = {"service": a["service"],
           **({"area": r} if dom in S.AREA_DOMAINS and len(ents) == len(c.h.of(dom, r)) else {}),
           "entity_id": [e.eid for e in ents]}
    if a.get("data"):
        act["data"] = a["data"]
    c.control([act], R.choice(["Okay, ich habe ", "Erledigt, ich habe "])
              + describe(c.h, act) + ".")
    return True


def turn_brightness(c):
    if not c.last or len(c.last) != 1 or c.last[0]["service"] != "light.turn_on":
        return False
    ids = c.last[0]["entity_id"]
    k = R.random()
    if k < 0.4:
        user, data = R.choice(["Etwas heller", "Noch heller", "Mach es heller"]), {"brightness_step_pct": 20}
    elif k < 0.8:
        user, data = R.choice(["Etwas dunkler", "Noch dunkler", "Mach es dunkler"]), {"brightness_step_pct": -20}
    else:
        p = R.choice([10, 30, 50, 70])
        user, data = f"Auf {p} Prozent", {"brightness_pct": p}
    act = {"service": "light.turn_on",
           **({"area": c.last[0]["area"]} if "area" in c.last[0] else {}),
           "entity_id": ids, "data": data}
    c.user(user)
    c.control([act], "Okay, ich habe " + describe(c.h, act) + ".")
    return True


def turn_check(c):
    """'Ist es jetzt an?' -> get_state on the last devices."""
    if not c.last:
        return False
    ids = c.last[-1]["entity_id"]
    area = c.last[-1].get("area")
    ents = [e for e in c.h.ents if e.eid in ids]
    if not ents or ents[0].domain not in ("light", "switch", "cover", "lock", "fan", "media_player"):
        return False
    plural = len(ents) > 1 or ents[0].plural or is_plural_name(ents[0].name)
    pron = "sie" if plural else {"m": "er", "f": "sie", "n": "es"}[ents[0].gender]
    verb = "Sind" if plural else "Ist"
    pairs = {"cover": [("offen", "offen"), ("zu", "geschlossen"), ("unten", "geschlossen"),
                       ("oben", "offen")],
             "lock": [("abgeschlossen", "abgeschlossen"), ("offen", "nicht abgeschlossen")]}
    word_q, asked = R.choice(pairs.get(ents[0].domain, [("an", "an"), ("aus", "aus")]))
    question = f"{verb} {pron} jetzt {word_q}?"
    words = {_state_word(e) for e in ents}
    states = ", ".join(f"{e.name} {'sind' if e.plural else ist(e.name)} {_state_word(e)}"
                       for e in ents)
    if R.random() < 0.6 and len(words) == 1 and words <= {
            "an", "aus", "offen", "geschlossen", "abgeschlossen", "nicht abgeschlossen"}:
        c.user(question)
        word = words.pop()
        yes = "Ja" if word == asked else "Nein"
        c.get_state(ents, f"{yes}, laut Home Assistant: {states}.", area)
    else:
        c.user(R.choice(["Hat das geklappt?", "Stimmt das wirklich?", "Kannst du das prüfen?"]))
        c.get_state(ents, f"Laut Home Assistant: {states}.", area)
    return True


OPENERS = [(turn_command, 6), (turn_question, 2), (turn_chat, 2), (turn_error, 1),
           (turn_unknown, 1)]
NEXT = [(turn_command, 4), (turn_question, 2), (turn_which, 4), (turn_undo, 3),
        (turn_correct, 2), (turn_also, 2), (turn_brightness, 1), (turn_check, 2),
        (turn_summary, 2), (turn_error, 1), (turn_unknown, 1), (turn_chat, 1)]


def s_conversation(h, loc):
    """3-6 turns; the loss covers every assistant turn, the eval checks the last."""
    c = Conv(h, loc)
    n = R.choice([3, 3, 4, 4, 5, 6])
    pool = OPENERS
    turns = 0
    forced = FORCE.get("conv_turn")
    done = forced is None
    for _ in range(n * 6):
        if not done and turns >= 1 and forced(c):
            # the turn type this sample stands for, as early as it fits
            done = True
            turns += 1
            if turns >= n:
                break
            continue
        if not done and turns >= n - 1:
            continue          # keep the last slot for the forced turn
        fn = R.choices([p[0] for p in pool], [p[1] for p in pool])[0]
        if fn(c):
            turns += 1
            pool = NEXT
            if turns >= n:
                break
    if turns < 3 or not done:
        return None
    return c.msgs, {"cat": "conversation", "gold": [], "gold_last": c.gold_last}


CATEGORIES = [
    (s_command, 46), (s_compound, 8), (s_question, 24), (s_relative_climate, 2),
    (s_unknown, 9), (s_chat, 3), (s_error, 5), (s_followup, 8),
    (s_missing_type, 6), (s_appliance_question, 3), (s_conversation, 12),
    (_error_room, 3), (_named_room_light, 5),
]


def history_prefix(h, loc):
    """An earlier exchange in the same conversation (small talk or a command)."""
    if R.random() < 0.4:
        users, answers = R.choice(CHAT)
        return [{"role": "user", "content": voice(R.choice(users))},
                {"role": "assistant", "content": R.choice(answers)}]
    out = s_command(h, loc)
    return out[0][1:] if out else []


QKINDS = ["temp", "outdoor", "forecast", "climate", "onoff", "which_lights", "which_covers", "windows",
          "door", "car", "lock",
          "alarm", "media", "humidity", "humidity_spot", "power", "generic", "robot_battery",
          "presence"]


# v21 stayed silent on clear requests that sounded like talk: "Du, ich will
# den Sender Fritz hören", "Mir ist kalt im Gäste-WC, danke", "das Licht im
# Dachgeschoss aus". Noise owns those surfaces (an address in front, no
# punctuation, lower case, a statement); these cases give real commands,
# music requests and questions the same surface, so only the content decides.
SPOKEN_PREFIXES = ["Du, ", "Hör mal, ", "Ey, ", "Also, ", "Ach, ", "Weißt du was, ", "Hey, ",
                   "Okay, ", "So, ", "Du ", "Ach ja, ", "Na, "]
_SPOKEN_CASES = {}


def spoken_surface(text: str) -> str:
    """The user text with the surface noise sentences have (at least one change)."""
    for _ in range(5):
        out = text
        if R.random() < 0.45:
            out = R.choice(SPOKEN_PREFIXES) + (out[0].lower() + out[1:]
                                                if not out[1:2].isupper() else out)
        words = out.split(" ")
        if R.random() < 0.2 and len(words) > 2:
            i = R.randrange(1, min(4, len(words)))
            out = " ".join(words[:i] + [R.choice(["äh", "ähm", "hm"])] + words[i:])
        if R.random() < 0.15 and not out.rstrip().endswith("?"):
            out = out.rstrip(".!") + R.choice([", danke", " danke", ", danke dir", " bitte"])
        r = R.random()
        if r < 0.35:
            out = out.rstrip("?.!")
        elif r < 0.55:
            out = out.rstrip("?.!").lower()
        if out != text:
            return out
    return text


def s_spoken(h, loc):
    """A command, music request or question of another case, said the way
    noise is said; the gold stays that of the inner case."""
    kind = FORCE["spoken"]
    if kind not in _SPOKEN_CASES:
        _SPOKEN_CASES[kind] = [c for c in build_cases()
                               if (c[0].startswith(kind + ":") or
                                   (kind == "command" and c[0] == "relative_climate"))
                               and c[1] is not s_spoken]
    name, fn, force = R.choice(_SPOKEN_CASES[kind])
    FORCE.clear()
    FORCE.update(force)
    out = fn(h, loc)
    if not out:
        return None
    msgs, meta = out
    if not (meta.get("gold_last", meta.get("gold"))):
        return None
    last = max(i for i, m in enumerate(msgs) if m["role"] == "user")
    msgs[last] = {**msgs[last], "content": spoken_surface(msgs[last]["content"])}
    meta["inner_case"] = name
    return msgs, meta


def build_cases():
    """Every case gets the same share of the dataset, rare ones included:
    one case per command intent, per question kind, per error/unknown
    variant and per conversation turn type."""
    cases = [(f"command:{fn.__name__}", s_command, {"intent": fn}) for fn, _ in COMMANDS]
    cases += [(f"command:svc:{svc}", s_command, {"svc": svc, "svc_intent": fn})
              for svc, fn in SERVICE_CASES]
    cases += [("command:cover_room_group", s_command, {"intent": i_cover, "room_group": True})]
    cases += [("command:radiator_next_to_ac", s_command,
               {"intent": i_climate, "radiator_ac": True})]
    # v37: the split unit named next to a radiator, and the asked-for kind missing
    cases += [("command:ac_next_to_radiator", s_command, {"intent": i_climate_ac}),
              ("unknown:climate_kind_missing", s_climate_missing, {})]
    cases += [(f"question:{k}", s_question, {"qkind": k}) for k in QKINDS]
    cases += [("question:humidity_spot_station", s_question,
               {"qkind": "humidity_spot", "station": True})]
    cases += [("compound", s_compound, {}), ("compound:question", s_compound_question, {}),
              ("relative_climate", s_relative_climate, {}),
              ("unknown:device", s_unknown, {"unknown": "device"}),
              ("unknown:room", s_unknown, {"unknown": "room"}),
              ("chat", s_chat, {}),
              ("noise:talk", s_noise, {"noise": "talk"}),
              ("noise:asr", s_noise, {"noise": "asr"}),
              ("noise:command", s_noise_command, {}),
              ("noise:playing", s_noise, {"noise": "mix", "playing": True}),
              ("command:playing", s_command_playing, {}),
              ("spoken:command", s_spoken, {"spoken": "command"}),
              ("spoken:music", s_spoken, {"spoken": "music"}),
              ("spoken:question", s_spoken, {"spoken": "question"}),
              ("unclear:fragment", s_unclear, {"unclear": "fragment"}),
              ("unclear:word", s_unclear, {"unclear": "word"}),
              ("unclear:vague", s_unclear, {"unclear": "vague"}),
              ("appliance_question", s_appliance_question, {}),
              ("followup", s_followup, {}), ("error:single", s_error_single, {}),
              ("error:partial", _error_partial, {}), ("error:question", _error_question, {}),
              ("error:room", _error_room, {}),
              ("error:room_named_q", _error_room, {"eroom": "named_q"}),
              ("named_room_light", _named_room_light, {}),
              ("no_areas", s_no_areas, {})]
    # "Fernseher im Schlafzimmer" while the only TV is in the living room: one
    # case per device kind, otherwise each kind gets a sixth of one case
    # v12 had one case per kind: the refusal share almost doubled and the
    # model refused real commands; keep one mixed case plus the TV case
    cases += [("unknown:missing_type", s_missing_type, {"mtype": "other"}),
              ("unknown:missing_media_player", s_missing_type, {"mtype": "media_player"})]
    seen = set()
    for fn, _ in NEXT:
        if fn not in seen:
            seen.add(fn)
            cases.append((f"conversation:{fn.__name__}", s_conversation, {"conv_turn": fn}))
    # "Licht in der Küche an" -> "Nein, ich meinte im Esszimmer": undo every
    # kitchen light, switch every dining room light
    cases.append(("conversation:room_correct", s_conversation,
                  {"conv_turn": turn_correct, "intent": i_light_room_phrase}))
    cases.append(("conversation:correct_recap", s_conversation,
                  {"conv_turn": turn_correct_recap, "intent": i_light_room_phrase}))
    for hook in CASE_HOOKS:
        cases += hook()
    return cases


SHORT_OK = ["Erledigt.", "Okay.", "Gemacht.", "Ist erledigt."]
BARE = {"Erledigt.", "Okay.", "Gemacht.", "Ist erledigt.", "Pausiert.", "Lauter gestellt.",
        "Leiser gestellt.", "Nächster Titel.", "Gestoppt.", "Vorheriger Titel."}
DESCRIBED = {"turn_on", "turn_off", "open_cover", "close_cover", "stop_cover", "lock", "unlock",
             "media_play", "media_pause", "media_stop", "media_next_track",
             "media_previous_track", "volume_up", "volume_down", "start", "pause",
             "return_to_base", "start_mowing", "dock", "open_valve", "close_valve", "press",
             "set_temperature", "set_cover_position", "set_percentage", "volume_set",
             # assist services, worded by DESCRIBE_HOOKS
             "add_item", "complete_item", "remove_item", "search_and_play", "seek_relative",
             "shuffle_set",
             "repeat_set", "volume_mute", "set_humidity", "set_valve_position"}


def apply_verbosity(h, msgs):
    """Answers after a successful control call follow the answer length:
    short -> a word or two, long/detailed -> never a bare 'Erledigt.'."""
    if VERBOSITY == "medium":
        return
    for i in range(2, len(msgs)):
        m, res, call = msgs[i], msgs[i - 1], msgs[i - 2]
        if m["role"] != "assistant" or m.get("tool_calls") or res["role"] != "tool" \
                or not call.get("tool_calls") or \
                call["tool_calls"][0]["function"]["name"] != "control":
            continue
        try:
            result = json.loads(res["content"])
        except ValueError:
            continue
        if not isinstance(result, dict) or result.get("success") is not True:
            continue
        if VERBOSITY == "short":
            if R.random() < 0.7:
                m["content"] = R.choice(SHORT_OK)
            continue
        if m["content"] not in BARE:
            continue
        acts = json.loads(call["tool_calls"][0]["function"]["arguments"])["actions"]
        if not all(a["service"].split(".", 1)[1] in DESCRIBED for a in acts):
            continue
        for a in acts:
            a.setdefault("entity_id", [])
        m["content"] = "Ich habe " + describe_all(h, acts) + "."


def make_sample(case):
    global VERBOSITY
    name, fn, force = case
    for _ in range(20):
        VERBOSITY = R.choices([v for v, _ in VERBOSITY_WEIGHTS],
                              [w for _, w in VERBOSITY_WEIGHTS])[0]
        size = R.choice([R.randint(8, 18), R.randint(18, 35), R.randint(25, 45),
                         R.randint(35, 60), R.randint(60, 110),
                         R.randint(90, 160)])
        h = House(size)
        loc = R.choice(h.rooms) if R.random() < 0.25 else None
        h.pick_sat_player(loc)
        FORCE.clear()
        FORCE.update(force)
        try:
            out = fn(h, loc)
        finally:
            FORCE.clear()
        if out:
            msgs, meta = out
            if meta["cat"] not in ("followup", "conversation") and \
                    not meta.pop("no_history", False) and R.random() < 0.2:
                msgs = msgs[:1] + history_prefix(h, loc) + msgs[1:]
            apply_verbosity(h, msgs)
            meta["location"] = loc
            meta["case"] = name
            meta["verbosity"] = VERBOSITY
            meta["groups"] = [e.eid for e in h.ents if e.label in ("__group__", "__roomgroup__")]
            return {"locale": LANG, "messages": msgs, "meta": meta}
    return None


def main(argv):
    """argv: OUT.jsonl N [SEED]. N may be "per_case:K" for K samples per case."""
    out = Path(argv[0])
    R.seed(int(argv[2]) if len(argv) > 2 else 1)
    cases = build_cases()
    n = len(cases) * int(argv[1].split(":")[1]) if argv[1].startswith("per_case:") \
        else int(argv[1])
    target = {c[0]: n // len(cases) + (1 if i < n % len(cases) else 0)
              for i, c in enumerate(cases)}
    count = {c[0]: 0 for c in cases}
    fails = {c[0]: 0 for c in cases}
    exhausted = set()
    rows, seen = [], set()
    while len(rows) < n:
        open_ = [c for c in cases if c[0] not in exhausted]
        if not open_:
            break
        active = [c for c in open_ if count[c[0]] < target[c[0]]]
        if not active:
            # an exhausted case left quota behind: share it among the others
            for c in open_:
                target[c[0]] += 1
            continue
        low = min(count[c[0]] for c in active)
        case = R.choice([c for c in active if count[c[0]] == low])
        s = make_sample(case)
        key = None
        if s:
            last_user = [m["content"] for m in s["messages"] if m["role"] == "user"][-1]
            # the answer is part of the key: an area query ("Welche Fenster
            # sind offen?") has the same question and call in every house,
            # but a different answer
            answer = s["messages"][-1].get("content") or ""
            key = last_user + str(s["meta"].get("gold")) + str(s["meta"].get("gold_last")) + answer
        if not s or key in seen:
            fails[case[0]] += 1
            if fails[case[0]] >= 300:      # no new distinct samples left
                exhausted.add(case[0])
            continue
        fails[case[0]] = 0
        seen.add(key)
        rows.append(s)
        count[case[0]] += 1
    R.shuffle(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cats = {}
    for r in rows:
        cats[r["meta"]["cat"]] = cats.get(r["meta"]["cat"], 0) + 1
    print(f"{len(rows)} samples -> {out}: {cats}")
    print(f"{len(cases)} cases, {min(count.values())}-{max(count.values())} samples each"
          + (f"; exhausted: {sorted(exhausted)}" if exhausted else ""))

