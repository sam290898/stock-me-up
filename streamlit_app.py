import streamlit as st
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
import plotly.graph_objects as go
import numpy as np

# --------------------------------------------------
# Utility Functions
# --------------------------------------------------

@st.cache_data
def fetch_data(tickers, start, end, interval):
    """Fetch stock data for tickers and return stacked DataFrame."""
    data = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        interval=interval,
        group_by='ticker',
        auto_adjust=True,
        progress=False
    )

    all_data = pd.DataFrame()
    for ticker in tickers:
        try:
            stock_data = data[ticker].copy()
            stock_data['Ticker'] = ticker
            all_data = pd.concat([all_data, stock_data])
        except KeyError:
            st.warning(f"No data for {ticker}, skipping.")
    all_data.reset_index(inplace=True)
    return all_data


def plot_candlestick(df, ticker):
    """Plot candlestick chart using Plotly."""
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=df['Date'],
                open=df['Open'],
                high=df['High'],
                low=df['Low'],
                close=df['Close'],
                name=ticker
            )
        ]
    )
    fig.update_layout(
        title=f"{ticker} Candlestick Chart",
        xaxis_title="Date",
        yaxis_title="Price",
        xaxis_rangeslider_visible=False,
        height=600
    )
    st.plotly_chart(fig, use_container_width=True)


def apply_query(df, query):
    """Safely apply user-defined query string to DataFrame."""
    try:
        result = df.query(query)
        return result
    except Exception as e:
        st.error(f"Invalid query: {e}")
        return pd.DataFrame()

# --------------------------------------------------
# Pattern Detection Functions
# --------------------------------------------------

def detect_bullish_engulfing(df):
    df = df.copy()
    df['Prev_Close'] = df['Close'].shift(1)
    df['Prev_Open'] = df['Open'].shift(1)
    condition = (df['Close'] > df['Open']) & (df['Prev_Close'] < df['Prev_Open']) & (df['Open'] < df['Prev_Close']) & (df['Close'] > df['Prev_Open'])
    df = df[condition]
    df['Pattern'] = "Bullish Engulfing"
    return df


def detect_ma_crossover(df, short=20, long=50):
    df = df.copy()
    df['MA_Short'] = df['Close'].rolling(short).mean()
    df['MA_Long'] = df['Close'].rolling(long).mean()
    df['Signal'] = np.where((df['MA_Short'] > df['MA_Long']) & (df['MA_Short'].shift(1) <= df['MA_Long'].shift(1)), 1, 0)
    df = df[df['Signal'] == 1]
    df['Pattern'] = f"MA Crossover ({short}/{long})"
    return df


def detect_rsi_crossover(df, period=14, oversold=30, overbought=70):
    df = df.copy()
    delta = df['Close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))
    df['Signal'] = np.where((df['RSI'] > oversold) & (df['RSI'].shift(1) <= oversold), 1, 0)
    df = df[df['Signal'] == 1]
    df['Pattern'] = f"RSI Oversold Crossover (period={period})"
    return df


def detect_upper_half_consolidation(df, N=3, require_positive=True, compare_high_low=True, check_upper_half=True):
    """
    Detects ALL occurrences where:
    - Candle A (current candle) optionally must be positive
    - The next N candles after A:
        * Have High < High(A) and Low > Low(A)  [if compare_high_low=True]
        * Have Low > (High(A)+Low(A))/2 (upper half of A)  [if check_upper_half=True]
    """
    df = df.copy().reset_index(drop=True)
    patterns = []

    for i in range(len(df) - N - 1):
        A = df.iloc[i]

        if require_positive and A['Close'] <= A['Open']:
            continue

        high_A = A['High']
        low_A = A['Low']
        mid_A = (high_A + low_A) / 2

        next_candles = df.iloc[i + 1 : i + 1 + N]

        cond = pd.Series(True, index=next_candles.index)
        if compare_high_low:
            cond &= (next_candles['High'] < high_A) & (next_candles['Low'] > low_A)
        if check_upper_half:
            cond &= (next_candles['Low'] > mid_A)

        if cond.all():
            matched = df.iloc[i : i + N + 1].copy()
            matched['Pattern'] = f"Upper Half Consolidation (A + next {N})"
            matched['Base_Index'] = i
            patterns.append(matched)

    if patterns:
        return pd.concat(patterns, ignore_index=True)
    else:
        return pd.DataFrame()

# --------------------------------------------------
# Streamlit Layout
# --------------------------------------------------

st.set_page_config(page_title="Stock Data Explorer", layout="wide")

st.title("📊 Stock Data Explorer (Nifty50 + Technical Patterns)")
st.write("Explore price data, run pattern detection, and visualize results interactively.")

# Sidebar controls
with st.sidebar:
    st.header("Configuration Panel")

    interval = st.selectbox(
        "Select interval:",
        ("1d", "1wk", "1mo"),
        format_func=lambda x: {"1d": "Daily", "1wk": "Weekly", "1mo": "Monthly"}[x]
    )

    # Date range
    default_start = datetime.now() - timedelta(days=365)
    default_end = datetime.now()
    date_range = st.date_input(
        "Select Date Range:",
        value=(default_start, default_end),
        min_value=datetime(2010, 1, 1),
        max_value=datetime.now()
    )
    if isinstance(date_range, tuple):
        start_date, end_date = date_range
    else:
        start_date, end_date = default_start, default_end

    mode = st.radio("Mode:", ["🧠 Prebuilt Logic", "🧩 Custom Query"])

    if mode == "🧠 Prebuilt Logic":
        template = st.selectbox(
            "Select Strategy Template:",
            ("Bullish Engulfing", "MA Crossover (20/50)", "RSI Oversold Crossover", "Upper Half Consolidation")
        )

        if template == "Upper Half Consolidation":
            st.markdown("### Configure Upper Half Consolidation")
            N = st.slider("Candles to check after A (N):", 2, 50, 3)
            require_positive = st.checkbox("Require Candle A to be Positive", value=True)
            compare_high_low = st.checkbox("Compare High/Low with A Candle", value=True)
            check_upper_half = st.checkbox("Require all in upper half of A", value=True)
        else:
            N = 3
            require_positive = True
            compare_high_low = True
            check_upper_half = True

    else:
        query_box = st.text_area("Enter custom query:", "Close > Open")

    # ✅ Add a "Run Analysis" button
    run_button = st.button("🚀 Run Analysis")

# --------------------------------------------------
# Fetch & Analyze Data on Button Click
# --------------------------------------------------

if run_button:
    nifty50_tickers = ["360ONE.NS", "3MINDIA.NS", "ABB.NS", "ACC.NS", "ACMESOLAR.NS", "AIAENG.NS",
    "APLAPOLLO.NS", "AUBANK.NS", "AWL.NS", "AADHARHFC.NS", "AARTIIND.NS",
    "AAVAS.NS", "ABBOTINDIA.NS", "ACE.NS", "ADANIENSOL.NS", "ADANIENT.NS",
    "ADANIGREEN.NS", "ADANIPORTS.NS", "ADANIPOWER.NS", "ATGL.NS", "ABCAPITAL.NS",
    "ABFRL.NS", "ABREL.NS", "ABSLAMC.NS", "AEGISLOG.NS", "AFCONS.NS",
    "AFFLE.NS", "AJANTPHARM.NS", "AKUMS.NS", "APLLTD.NS", "ALIVUS.NS",
    "ALKEM.NS", "ALKYLAMINE.NS", "ALOKINDS.NS", "ARE&M.NS", "AMBER.NS",
    "AMBUJACEM.NS", "ANANDRATHI.NS", "ANANTRAJ.NS", "ANGELONE.NS", "APARINDS.NS",
    "APOLLOHOSP.NS", "APOLLOTYRE.NS", "APTUS.NS", "ASAHIINDIA.NS",
    "ASHOKLEY.NS", "ASIANPAINT.NS", "ASTERDM.NS", "ASTRAZEN.NS", "ASTRAL.NS",
    "ATUL.NS", "AUROPHARMA.NS", "AIIL.NS", "DMART.NS", "AXISBANK.NS",
    "BASF.NS", "BEML.NS", "BLS.NS", "BSE.NS", "BAJAJ-AUTO.NS", "BAJFINANCE.NS",
    "BAJAJFINSV.NS", "BAJAJHLDNG.NS", "BAJAJHFL.NS", "BALKRISIND.NS",
    "BALRAMCHIN.NS", "BANDHANBNK.NS", "BANKBARODA.NS", "BANKINDIA.NS",
    "MAHABANK.NS", "BATAINDIA.NS", "BAYERCROP.NS", "BERGEPAINT.NS", "BDL.NS",
    "BEL.NS", "BHARATFORG.NS", "BHEL.NS", "BPCL.NS", "BHARTIARTL.NS",
    "BHARTIHEXA.NS", "BIKAJI.NS", "BIOCON.NS", "BSOFT.NS", "BLUEDART.NS",
    "BLUESTARCO.NS", "BBTC.NS", "BOSCHLTD.NS", "FIRSTCRY.NS", "BRIGADE.NS",
    "BRITANNIA.NS", "MAPMYINDIA.NS", "CCL.NS", "CESC.NS", "CGPOWER.NS",
    "CRISIL.NS", "CAMPUS.NS", "CANFINHOME.NS", "CANBK.NS", "CAPLIPOINT.NS",
    "CGCL.NS", "CARBORUNIV.NS", "CASTROLIND.NS", "CEATLTD.NS", "CENTRALBK.NS",
    "CDSL.NS", "CENTURYPLY.NS", "CERA.NS", "CHALET.NS", "CHAMBLFERT.NS",
    "CHENNPETRO.NS", "CHOLAHLDNG.NS", "CHOLAFIN.NS", "CIPLA.NS", "CUB.NS",
    "CLEAN.NS", "COALINDIA.NS", "COCHINSHIP.NS", "COFORGE.NS", "COHANCE.NS",
    "COLPAL.NS", "CAMS.NS", "CONCORDBIO.NS", "CONCOR.NS", "COROMANDEL.NS",
    "CRAFTSMAN.NS", "CREDITACC.NS", "CROMPTON.NS", "CUMMINSIND.NS", "CYIENT.NS",
    "DCMSHRIRAM.NS", "DLF.NS", "DOMS.NS", "DABUR.NS", "DALBHARAT.NS",
    "DATAPATTNS.NS", "DEEPAKFERT.NS", "DEEPAKNTR.NS", "DELHIVERY.NS",
    "DEVYANI.NS", "DIVISLAB.NS", "DIXON.NS", "LALPATHLAB.NS", "DRREDDY.NS",
    "EIDPARRY.NS", "EIHOTEL.NS", "EICHERMOT.NS", "ELECON.NS", "ELGIEQUIP.NS",
    "EMAMILTD.NS", "EMCURE.NS", "ENDURANCE.NS", "ENGINERSIN.NS", "ERIS.NS",
    "ESCORTS.NS", "ETERNAL.NS", "EXIDEIND.NS", "NYKAA.NS", "FEDERALBNK.NS",
    "FACT.NS", "FINCABLES.NS", "FINPIPE.NS", "FSL.NS", "FIVESTAR.NS",
    "FORTIS.NS", "GAIL.NS", "GVT&D.NS", "GMRAIRPORT.NS", "GRSE.NS", "GICRE.NS",
    "GILLETTE.NS", "GLAND.NS", "GLAXO.NS", "GLENMARK.NS", "MEDANTA.NS",
    "GODIGIT.NS", "GPIL.NS", "GODFRYPHLP.NS", "GODREJAGRO.NS", "GODREJCP.NS",
    "GODREJIND.NS", "GODREJPROP.NS", "GRANULES.NS", "GRAPHITE.NS", "GRASIM.NS",
    "GRAVITA.NS", "GESHIP.NS", "FLUOROCHEM.NS", "GUJGASLTD.NS", "GMDCLTD.NS",
    "GNFC.NS", "GPPL.NS", "GSPL.NS", "HEG.NS", "HBLENGINE.NS", "HCLTECH.NS",
    "HDFCAMC.NS", "HDFCBANK.NS", "HDFCLIFE.NS", "HFCL.NS", "HAPPSTMNDS.NS",
    "HAVELLS.NS", "HEROMOTOCO.NS", "HSCL.NS", "HINDALCO.NS", "HAL.NS",
    "HINDCOPPER.NS", "HINDPETRO.NS", "HINDUNILVR.NS", "HINDZINC.NS",
    "POWERINDIA.NS", "HOMEFIRST.NS", "HONASA.NS", "HONAUT.NS", "HUDCO.NS",
    "HYUNDAI.NS", "ICICIBANK.NS", "ICICIGI.NS", "ICICIPRULI.NS", "IDBI.NS",
    "IDFCFIRSTB.NS", "IFCI.NS", "IIFL.NS", "INOXINDIA.NS", "IRB.NS", "IRCON.NS",
    "ITC.NS", "ITI.NS", "INDGN.NS", "INDIACEM.NS", "INDIAMART.NS", "INDIANB.NS",
    "IEX.NS", "INDHOTEL.NS", "IOC.NS", "IOB.NS", "IRCTC.NS", "IRFC.NS",
    "IREDA.NS", "IGL.NS", "INDUSTOWER.NS", "INDUSINDBK.NS", "NAUKRI.NS",
    "INFY.NS", "INOXWIND.NS", "INTELLECT.NS", "INDIGO.NS", "IGIL.NS", "IKS.NS",
    "IPCALAB.NS", "JBCHEPHARM.NS", "JKCEMENT.NS", "JBMA.NS", "JKTYRE.NS",
    "JMFINANCIL.NS", "JSWENERGY.NS", "JSWINFRA.NS", "JSWSTEEL.NS", "JPPOWER.NS",
    "J&KBANK.NS", "JINDALSAW.NS", "JSL.NS", "JINDALSTEL.NS", "JIOFIN.NS",
    "JUBLFOOD.NS", "JUBLINGREA.NS", "JUBLPHARMA.NS", "JWL.NS", "JUSTDIAL.NS",
    "JYOTHYLAB.NS", "JYOTICNC.NS", "KPRMILL.NS", "KEI.NS", "KNRCON.NS",
    "KPITTECH.NS", "KAJARIACER.NS", "KPIL.NS", "KALYANKJIL.NS",
    "KANSAINER.NS", "KARURVYSYA.NS", "KAYNES.NS", "KEC.NS", "KFINTECH.NS",
    "KIRLOSBROS.NS", "KIRLOSENG.NS", "KOTAKBANK.NS", "KIMS.NS", "LTF.NS",
    "LTTS.NS", "LICHSGFIN.NS", "LTFOODS.NS", "LTIM.NS", "LT.NS",
    "LATENTVIEW.NS", "LAURUSLABS.NS", "LEMONTREE.NS", "LICI.NS", "LINDEINDIA.NS",
    "LLOYDSME.NS", "LODHA.NS", "LUPIN.NS", "MMTC.NS", "MRF.NS", "MGL.NS",
    "MAHSEAMLES.NS", "M&MFIN.NS", "M&M.NS", "MANAPPURAM.NS", "MRPL.NS",
    "MANKIND.NS", "MARICO.NS", "MARUTI.NS", "MASTEK.NS", "MFSL.NS",
    "MAXHEALTH.NS", "MAZDOCK.NS", "METROPOLIS.NS", "MINDACORP.NS", "MSUMI.NS",
    "MOTILALOFS.NS", "MPHASIS.NS", "MCX.NS", "MUTHOOTFIN.NS", "NATCOPHARM.NS",
    "NBCC.NS", "NCC.NS", "NHPC.NS", "NLCINDIA.NS", "NMDC.NS", "NSLNISP.NS",
    "NTPCGREEN.NS", "NTPC.NS", "NH.NS", "NATIONALUM.NS", "NAVA.NS",
    "NAVINFLUOR.NS", "NESTLEIND.NS", "NETWEB.NS", "NETWORK18.NS",
    "NEULANDLAB.NS", "NEWGEN.NS", "NAM-INDIA.NS", "NIVABUPA.NS", "NUVAMA.NS",
    "OBEROIRLTY.NS", "ONGC.NS", "OIL.NS", "OLAELEC.NS", "OLECTRA.NS", "PAYTM.NS",
    "OFSS.NS", "POLICYBZR.NS", "PCBL.NS", "PGEL.NS", "PIIND.NS",
    "PNBHOUSING.NS", "PNCINFRA.NS", "PTCIL.NS", "PVRINOX.NS", "PAGEIND.NS",
    "PATANJALI.NS", "PERSISTENT.NS", "PETRONET.NS", "PFIZER.NS",
    "PHOENIXLTD.NS", "PIDILITIND.NS", "PEL.NS", "PPLPHARMA.NS", "POLYMED.NS",
    "POLYCAB.NS", "POONAWALLA.NS", "PFC.NS", "POWERGRID.NS", "PRAJIND.NS",
    "PREMIERENE.NS", "PRESTIGE.NS", "PNB.NS", "RRKABEL.NS", "RBLBANK.NS",
    "RECLTD.NS", "RHIM.NS", "RITES.NS", "RADICO.NS", "RVNL.NS", "RAILTEL.NS",
    "RAINBOW.NS", "RKFORGE.NS", "RCF.NS", "RTNINDIA.NS", "RAYMONDLSL.NS",
    "RAYMOND.NS", "REDINGTON.NS", "RELIANCE.NS", "ROUTE.NS", "SBFC.NS",
    "SBICARD.NS", "SBILIFE.NS", "SJVN.NS", "SKFINDIA.NS", "SRF.NS",
    "SAGILITY.NS", "SAILIFE.NS", "SAMMAANCAP.NS", "MOTHERSON.NS", "SAPPHIRE.NS",
    "SARDAEN.NS", "SAREGAMA.NS", "SCHAEFFLER.NS", "SCI.NS", "SHREECEM.NS",
    "RENUKA.NS", "SHRIRAMFIN.NS", "SHYAMMETL.NS", "SIEMENS.NS", "SIGNATURE.NS",
    "SOBHA.NS", "SOLARINDS.NS", "SONACOMS.NS", "SONATSOFTW.NS", "STARHEALTH.NS",
    "SBIN.NS", "SAIL.NS", "SWSOLAR.NS", "SUMICHEM.NS", "SUNPHARMA.NS",
    "SUNTV.NS", "SUNDARMFIN.NS", "SUNDRMFAST.NS", "SUPREMEIND.NS", "SUZLON.NS",
    "SWANENERGY.NS", "SWIGGY.NS", "SYNGENE.NS", "SYRMA.NS", "TBOTEK.NS",
    "TVSMOTOR.NS", "TANLA.NS", "TATACHEM.NS", "TATACOMM.NS", "TCS.NS",
    "TATACONSUM.NS", "TATAELXSI.NS", "TATAINVEST.NS", "TATAMOTORS.NS",
    "TATAPOWER.NS", "TATASTEEL.NS", "TATATECH.NS", "TECHM.NS", "TECHNOE.NS",
    "TEJASNET.NS", "NIACL.NS", "RAMCOCEM.NS", "THERMAX.NS", "TIMKEN.NS",
    "TITAGARH.NS", "TITAN.NS", "TORNTPHARM.NS", "TORNTPOWER.NS", "TARIL.NS",
    "TRENT.NS", "TRIDENT.NS", "TRIVENI.NS", "TRITURBINE.NS", "TIINDIA.NS",
    "UCOBANK.NS", "UNOMINDA.NS", "UPL.NS", "UTIAMC.NS", "ULTRACEMCO.NS",
    "UNIONBANK.NS", "UBL.NS", "UNITDSPR.NS", "USHAMART.NS", "VGUARD.NS",
    "VTL.NS", "VBL.NS", "MANYAVAR.NS", "VEDL.NS", "VIJAYA.NS", "VMM.NS",
    "IDEA.NS", "VOLTAS.NS", "WAAREEENER.NS", "WELCORP.NS", "WELSPUNLIV.NS",
    "WESTLIFE.NS", "WHIRLPOOL.NS", "WIPRO.NS", "WOCKPHARMA.NS", "YESBANK.NS",
    "ZFCVINDIA.NS", "ZEEL.NS", "ZENTEC.NS", "ZENSARTECH.NS", "ZYDUSLIFE.NS",
    "ECLERX.NS"]
    
    
    st.info(f"Fetching {interval} data for Nifty50 sample tickers between {start_date} and {end_date}...")
    data = fetch_data(nifty50_tickers, start_date, end_date, interval)

    results = []

    for ticker in nifty50_tickers:
        df = data[data["Ticker"] == ticker].copy()

        if mode == "🧠 Prebuilt Logic":
            if template == "Bullish Engulfing":
                detected = detect_bullish_engulfing(df)
            elif template == "MA Crossover (20/50)":
                detected = detect_ma_crossover(df)
            elif template == "RSI Oversold Crossover":
                detected = detect_rsi_crossover(df)
            elif template == "Upper Half Consolidation":
                detected = detect_upper_half_consolidation(
                    df, N=N,
                    require_positive=require_positive,
                    compare_high_low=compare_high_low,
                    check_upper_half=check_upper_half
                )
            else:
                detected = pd.DataFrame()
        else:
            detected = apply_query(df, query_box)

        if not detected.empty:
            results.append((ticker, detected))
            with st.expander(f"📈 {ticker} — {len(detected['Base_Index'].unique()) if 'Base_Index' in detected else len(detected)} signal(s) found"):
                plot_candlestick(df, ticker)
                cols_to_show = ['Date', 'Open', 'High', 'Low', 'Close']
                if 'Pattern' in detected.columns:
                    cols_to_show.append('Pattern')
                if 'Base_Index' in detected.columns:
                    cols_to_show.append('Base_Index')
                st.dataframe(
                    detected[cols_to_show].drop_duplicates(),
                    use_container_width=True
                )

    if results:
        st.success(f"{sum(len(x[1]) for x in results)} total signals found across {len(results)} tickers.")
        combined = pd.concat([r[1].assign(Ticker=r[0]) for r in results])
        st.download_button(
            "📥 Download Combined Results",
            data=combined.to_csv(index=False).encode("utf-8"),
            file_name=f"signals_{interval}.csv",
            mime="text/csv"
        )
    else:
        st.warning("No patterns detected or results returned for current configuration.")
else:
    st.info("👈 Configure your parameters and click **Run Analysis** to start.")

