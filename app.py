"""PCB muayene arayüzü:  streamlit run app.py"""
import os
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from pcb.classify import BoardModel
from pcb.dataset import CLASSES, CLASSES_TR, DEFAULT_ROOT, load_samples
from pcb.mixed import make_mixed
from pcb.pipeline import COLORS, draw, inspect, padded

st.set_page_config(page_title="PCB Kusur Tespiti", page_icon="🔬", layout="wide")


def hex_color(label):
    b, g, r = COLORS[label]
    return f"#{r:02x}{g:02x}{b:02x}"


st.html("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1280px;}
h1 {font-size: 1.9rem !important; letter-spacing: -0.02em; margin-bottom: 0 !important;}
.subtitle {color: #5b6663; margin: .15rem 0 1.1rem; font-size: .98rem;}
[data-testid="stMetric"] {background: #fff; border: 1px solid #e3e6e4; border-radius: 10px; padding: .7rem 1rem;}
[data-testid="stMetricLabel"] p {color: #5b6663; font-size: .82rem;}
[data-testid="stMetricValue"] {font-size: 1.45rem;}
.verdict {display: flex; gap: .7rem; align-items: center; padding: .8rem 1rem; border-radius: 10px;
          border: 1px solid; margin-bottom: .9rem; font-weight: 600;}
.verdict small {display: block; font-weight: 400; color: #4d5855; margin-top: .1rem; font-size: .88rem;}
.v-bad {background: #fdf1f0; border-color: #f2c9c5; color: #93261d;}
.v-ok {background: #edf7f2; border-color: #bfe3d0; color: #0c5f3e;}
.v-warn {background: #fdf6e6; border-color: #eedba8; color: #7a5a06;}
.chips {display: flex; flex-wrap: wrap; gap: .4rem; margin: .1rem 0 .7rem;}
.chip {display: inline-flex; align-items: center; gap: .4rem; background: #fff; border: 1px solid #e3e6e4;
       border-radius: 999px; padding: .18rem .65rem; font-size: .84rem; color: #1c2321;}
.chip.off {color: #97a09d;}
.dot {width: .68rem; height: .68rem; border-radius: 3px; border: 1px solid rgba(0,0,0,.35);}
.defect-title {display: flex; align-items: center; gap: .4rem; font-weight: 600; font-size: .92rem;}
.defect-sub {color: #5b6663; font-size: .8rem; margin-bottom: .3rem;}
.steps {counter-reset: s; list-style: none; padding: 0; margin: 0 0 .6rem; color: #4d5855; font-size: .86rem;}
</style>
""")


@st.cache_resource(max_entries=4, show_spinner=False)
def get_board(data: bytes):
    return BoardModel(decode(data))


@st.cache_resource(max_entries=8, show_spinner=False)
def run(test_bytes: bytes, ref_bytes: bytes):
    start = time.perf_counter()
    result = inspect(decode(test_bytes), get_board(ref_bytes))
    return result, time.perf_counter() - start


@st.cache_data(show_spinner=False)
def dataset_index():
    if not os.path.isdir(DEFAULT_ROOT):
        return []
    return [(s.name, s.board, s.defect_class, s.image_path, s.rotated_path, s.reference_path, len(s.boxes))
            for s in load_samples()]


@st.cache_data(max_entries=10, show_spinner=False)
def mixed_example(board: str):
    samples = load_samples(boards=[board])
    reference = cv2.imread(samples[0].reference_path)
    image, placed = make_mixed(samples, reference)
    ok, png = cv2.imencode(".png", image)
    return png.tobytes(), samples[0].reference_path, len(placed)


EMOJI = {"missing_hole": "🟥", "mouse_bite": "🟧", "open_circuit": "🟨", "short": "🟪", "spur": "🟦",
         "spurious_copper": "⬜"}


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read(path):
    with open(path, "rb") as f:
        return f.read()


st.title("PCB Kusur Tespiti")
st.html('<div class="subtitle">Devre kartını kusursuz referansıyla karşılaştırır, kusurları bulur ve türünü belirler.</div>')

index = dataset_index()
test_bytes = ref_bytes = expected = None

with st.sidebar:
    st.subheader("Kontrol edilecek kart")
    source = st.radio("Kaynak", ["Veri setinden örnek", "Tüm kusur türleri bir arada", "Kendi görselim"],
                      label_visibility="collapsed", index=0 if index else 2)
    if source == "Veri setinden örnek" and index:
        boards = sorted({i[1] for i in index})
        cls = st.radio("1) Hangi kusuru görmek istiyorsunuz?", CLASSES, format_func=CLASSES_TR.get,
                       index=CLASSES.index("short"))
        board = st.selectbox("2) Kart modeli", boards, index=boards.index("09") if "09" in boards else 0)
        rows = {i[0]: i for i in index if i[1] == board and i[2] == cls}
        name = st.selectbox("3) Görüntü", list(rows), key=f"goruntu_{board}_{cls}",
                            format_func=lambda n: "Görüntü " + n.rsplit("_", 1)[1])
        pick = rows[name]
        st.caption("Veri setindeki her fotoğrafta tek tür kusur bulunur. Başka bir kusuru görmek için 1. adımdan türü değiştirin.")
        rotated = st.toggle("Döndürülmüş hâlini kullan", value=True,
                            help="Veri setindeki ±10° döndürülmüş kopya. Hizalama adımını görmek için idealdir.")
        test_bytes = read(pick[4] if rotated else pick[3])
        ref_bytes = read(pick[5])
        expected = (pick[2], pick[6])
    elif source == "Tüm kusur türleri bir arada" and index:
        boards = sorted({i[1] for i in index})
        board = st.selectbox("Kart modeli", boards, index=boards.index("10") if "10" in boards else 0)
        with st.spinner("Karma örnek hazırlanıyor..."):
            test_bytes, ref_path, n_placed = mixed_example(board)
        ref_bytes = read(ref_path)
        expected = (None, n_placed)
        st.caption("Veri setinde her fotoğrafta tek tür kusur vardır. Bu seçenek, aynı kartın farklı "
                   "fotoğraflarındaki kusurları (her türden ikişer) tek bir kart görüntüsünde birleştirir. "
                   "Yalnızca gösterim içindir; ölçümlerde kullanılmamıştır.")
    else:
        test_file = st.file_uploader("Kontrol edilecek kart", type=["jpg", "jpeg", "png"])
        ref_file = st.file_uploader("Kusursuz referans kart", type=["jpg", "jpeg", "png"])
        if test_file and ref_file:
            test_bytes, ref_bytes = test_file.getvalue(), ref_file.getvalue()
    st.divider()
    st.caption("Yöntem: ORB ve homografi ile hizalama, toleranslı fark görüntüsü, eşikleme ve morfoloji, "
               "bakır bağlantı analizine dayalı kurallar. Derin öğrenme kullanılmaz.")

if not (test_bytes and ref_bytes):
    st.info("Başlamak için soldan kontrol edilecek kartın ve kusursuz referansının görselini yükleyin.")
    st.stop()

try:
    with st.spinner("Kart inceleniyor..."):
        result, seconds = run(test_bytes, ref_bytes)
except (ValueError, cv2.error) as err:
    st.error(f"Kart referansa hizalanamadı. Doğru referansı seçtiğinizden emin olun. ({err})")
    st.stop()

regions = result.regions
counts = Counter(r.label for r in regions)
reference = get_board(ref_bytes).reference

if not result.reliable:
    st.html('<div class="verdict v-warn"><div>Sonuç güvenilir değil'
            '<small>Kart referansla tam örtüşmedi. Farklı çekim veya farklı kart olabilir; kartı yeniden çekin.</small></div></div>')
elif regions:
    summary = ", ".join(f"{n} {CLASSES_TR[c].lower()}" for c, n in counts.most_common())
    st.html(f'<div class="verdict v-bad"><div>{len(regions)} kusur bulundu<small>{summary}</small></div></div>')
else:
    st.html('<div class="verdict v-ok"><div>Kusur bulunmadı'
            '<small>Kart referansla uyumlu görünüyor.</small></div></div>')

c1, c2, c3, c4 = st.columns(4)
c1.metric("Bulunan kusur", len(regions))
if expected:
    c2.metric("Etikette", expected[1], help=(f"Veri seti etiketi: {CLASSES_TR[expected[0]]}" if expected[0]
                                              else "Görüntüye yerleştirilen etiketli kusur sayısı"))
else:
    c2.metric("En sık", CLASSES_TR[counts.most_common(1)[0][0]] if regions else "Yok")
c3.metric("Eşleşme", f"{result.inliers:,}".replace(",", "."),
          help="RANSAC'ın doğru kabul ettiği öznitelik eşleşmesi sayısı")
c4.metric("Süre", f"{seconds:.1f} sn".replace(".", ","))

st.write("")
tab_result, tab_defects, tab_compare, tab_steps = st.tabs(["Sonuç", "Kusurlar", "Referansla karşılaştır", "Ara adımlar"])

with tab_result:
    found = [c for c in CLASSES if counts[c]]
    shown = st.pills("Görüntüde gösterilecek kusur türleri (tıklayarak açıp kapatın)", found, selection_mode="multi",
                     default=found, format_func=lambda c: f"{EMOJI[c]} {CLASSES_TR[c]} · {counts[c]}",
                     key="pills_" + "_".join(found)) if found else []
    annotated = draw(result.aligned, [r for r in regions if r.label in (shown or [])])
    st.image(rgb(annotated), width="stretch")
    ok, png = cv2.imencode(".png", annotated)
    if ok:
        st.download_button("Sonucu indir (PNG)", png.tobytes(), "pcb_sonuc.png", "image/png")

with tab_defects:
    if not regions:
        st.info("Gösterilecek kusur yok.")
    else:
        st.caption("Her kusur için kontrol edilen kart (solda) ve referans (sağda).")
        ordered = sorted(regions, key=lambda r: (CLASSES.index(r.label), r.box[1]))
        for start in range(0, len(ordered), 3):
            for col, r in zip(st.columns(3), ordered[start:start + 3]):
                x0, y0, x1, y1 = padded(r.box, 45, reference.shape)
                pair = np.hstack([result.aligned[y0:y1, x0:x1], np.full((y1 - y0, 4, 3), 255, np.uint8), reference[y0:y1, x0:x1]])
                with col:
                    st.html(f'<div class="defect-title"><span class="dot" style="background:{hex_color(r.label)}"></span>'
                            f'{CLASSES_TR[r.label]}</div>'
                            f'<div class="defect-sub">Konum ({r.box[0]}, {r.box[1]}) · {r.area} piksel</div>')
                    st.image(rgb(pair), width="stretch")
        with st.expander("Tablo olarak göster"):
            st.dataframe(pd.DataFrame([
                {"Tür": CLASSES_TR[r.label], "x": r.box[0], "y": r.box[1], "Genişlik": r.box[2] - r.box[0],
                 "Yükseklik": r.box[3] - r.box[1], "Alan (piksel)": r.area} for r in ordered
            ]), hide_index=True, width="stretch")

with tab_compare:
    a, b = st.columns(2)
    with a:
        st.image(rgb(result.aligned), caption="Kontrol edilen kart (hizalanmış)", width="stretch")
    with b:
        st.image(rgb(reference), caption="Kusursuz referans", width="stretch")

with tab_steps:
    st.caption("Sistemin kusuru bulurken ürettiği ara görüntüler. Beyaz bölgeler kusur adayıdır.")
    a, b = st.columns(2)
    with a:
        st.image(cv2.convertScaleAbs(result.diff, alpha=3), caption="Toleranslı fark görüntüsü (3 kat parlatılmış)", width="stretch")
    with b:
        st.image(result.mask, caption="Eşikleme ve morfoloji sonrası maske", width="stretch")
