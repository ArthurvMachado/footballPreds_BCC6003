"""
Mapa interativo dos jogadores no espaço das features (PCA), com destaque ao passar o mouse.

Uso:
    python mapa_jogadores.py
    python mapa_jogadores.py resultados_posicoes/posicoes_previstas.csv --busca "Lionel Messi" "Bastoni" "Neuer"
    python mapa_jogadores.py resultados_posicoes/prob_xgboost.csv --saida mapa.html --nao-abrir

Entrada:
    - posicoes_previstas.csv (gerado pelo notebook): usa as features padronizadas -> mesmo mapa do notebook
    - prob_<modelo>.csv (só probabilidades): não tem features; o mapa é feito sobre as probabilidades

Requisitos: pandas, numpy, scikit-learn, plotly
"""
import argparse
import re
import unicodedata
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

POSICOES = ["GOL", "ZAG", "LE", "LD", "VOL", "MEI", "PE", "PD", "ATA"]
NOME_POSICAO = {"GOL": "Goleiro", "ZAG": "Zagueiro", "LE": "Lateral esq.", "LD": "Lateral dir.", "VOL": "Volante/meio",
                "MEI": "Meia central", "PE": "Ponta esq.", "PD": "Ponta dir.", "ATA": "Centroavante"}
# Cores do tab10 do matplotlib, as mesmas do gráfico do notebook
TAB10 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22"]
CORES = dict(zip(POSICOES, TAB10))

BUSCA_PADRAO = ["Lionel Messi", "Bastoni", "Calhanoglu", "Dimarco", "Reece James", "Neuer"]
COLUNAS_INFO = {"atleta", "nome", "time", "liga", "posicao", "pureza", "segunda_posicao", "jogos_titular", "minutos",
                "prevista", "prob_prevista", "prob_real", "idx"}
RANDOM_STATE = 42


def normalizar_nome(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", s).strip().lower()


# ------------------------------------------------------------
# 1) Leitura e projeção PCA
# ------------------------------------------------------------
def carregar(caminho):
    res = pd.read_csv(caminho, encoding="utf-8-sig")
    res = res[res["posicao"].isin(POSICOES)].reset_index(drop=True)
    cols_p = [f"p_{p}" for p in POSICOES]
    P = res[cols_p].to_numpy(float)
    P = P / P.sum(1, keepdims=True)

    if "prevista" not in res:
        res["prevista"] = np.array(POSICOES)[P.argmax(1)]
    if "prob_prevista" not in res:
        res["prob_prevista"] = P.max(1)
    for c in ["time", "liga"]:
        if c not in res:
            res[c] = "—"
    if "minutos" not in res:
        res["minutos"] = np.nan

    feats = [c for c in res.columns
             if c not in COLUNAS_INFO and c not in cols_p and pd.api.types.is_numeric_dtype(res[c])]
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    if feats:
        X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(res[feats]))
        titulo = "Jogadores no espaço das features (cor = posição real)"
        print(f"{len(res):,} jogadores | PCA sobre {len(feats)} features")
    else:
        L = np.log(np.clip(P, 1e-4, 1))
        X = L - L.mean(1, keepdims=True)   # log-razão centrada das probabilidades
        titulo = "Jogadores no espaço das probabilidades do modelo (cor = posição real)"
        print(f"{len(res):,} jogadores | arquivo sem features: PCA sobre as probabilidades")
    Z = pca.fit_transform(X)
    return res, Z, pca, titulo


# ------------------------------------------------------------
# 2) Jogadores buscados
# ------------------------------------------------------------
def buscar(res, termos):
    nomes_norm = res["nome"].map(normalizar_nome)
    achados, sem_resultado = [], []
    for termo in termos:
        m = res[nomes_norm.str.contains(normalizar_nome(termo), regex=False)]
        (achados.append(m) if not m.empty else sem_resultado.append(termo))
    if sem_resultado:
        print(f"Sem resultado para: {sem_resultado}")
    sel = pd.concat(achados) if achados else res.iloc[0:0]
    sel = sel[~sel.index.duplicated()]
    if not sel.empty:
        print(sel[["nome", "time", "liga", "posicao", "prevista", "prob_prevista", "minutos"]].round(2).to_string())
    return sel


# ------------------------------------------------------------
# 3) Figura
# ------------------------------------------------------------
DICA = ("<b>%{customdata[0]}</b><br>%{customdata[1]} · %{customdata[2]}<br>"
        "Real: <b>%{customdata[3]}</b> → prevista: <b>%{customdata[4]}</b> (%{customdata[5]:.0%})<br>"
        "%{customdata[6]:,.0f} min<extra></extra>")


def dados_dica(df):
    return np.column_stack([
        df["nome"].astype(str), df["time"].fillna("—").astype(str), df["liga"].fillna("—").astype(str),
        df["posicao"].map(NOME_POSICAO), df["prevista"].map(NOME_POSICAO),
        df["prob_prevista"].to_numpy(), df["minutos"].to_numpy(),
    ])


def montar_figura(res, Z, pca, sel, titulo):
    fig = go.Figure()
    for p_ in POSICOES:
        m = (res["posicao"] == p_).to_numpy()
        if not m.any():
            continue
        fig.add_trace(go.Scatter(
            x=Z[m, 0], y=Z[m, 1], mode="markers", name=NOME_POSICAO[p_],
            marker=dict(size=5, color=CORES[p_], opacity=0.45),
            customdata=dados_dica(res[m]), hovertemplate=DICA,
        ))
        mx, my = np.median(Z[m], 0)
        fig.add_annotation(x=mx, y=my, text=f"<b>{p_}</b>", showarrow=False,
                           font=dict(size=15, color=CORES[p_]), bgcolor="rgba(255,255,255,0.7)")
    n_pos = len(fig.data)

    # Buscados: estrela vermelha com "real→prevista"
    if not sel.empty:
        zs = Z[sel.index.to_numpy()]
        fig.add_trace(go.Scatter(
            x=zs[:, 0], y=zs[:, 1], mode="markers+text", name="Buscados", showlegend=False,
            marker=dict(symbol="star", size=18, color="red", line=dict(color="white", width=1)),
            text=[f"{r['nome']} ({r['posicao']}→{r['prevista']})" for _, r in sel.iterrows()],
            textposition="top right", textfont=dict(size=11, color="black"),
            customdata=dados_dica(sel), hovertemplate=DICA,
        ))

    # Camada do destaque (preenchida pelo JavaScript no hover)
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers", showlegend=False, hoverinfo="skip", name="_destaque",
        marker=dict(size=20, color="rgba(0,0,0,0)", line=dict(color="black", width=2.5)),
    ))

    fig.update_layout(
        title=f"{titulo} – passe o mouse para destacar",
        xaxis_title=f"PC1 ({pca.explained_variance_ratio_[0]:.0%} da variância)",
        yaxis_title=f"PC2 ({pca.explained_variance_ratio_[1]:.0%} da variância)",
        template="simple_white", height=800, hovermode="closest",
        legend=dict(itemsizing="constant", font=dict(size=11), bgcolor="rgba(255,255,255,0.8)"),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    return fig, n_pos


# ------------------------------------------------------------
# 4) Hover: esmaece os outros pontos e circula o jogador
# ------------------------------------------------------------
JS_HOVER = """
var gd = document.getElementById('{plot_id}');
var nPos = __NPOS__, hl = gd.data.length - 1, base = [], ate = [];
for (var i = 0; i < nPos; i++) { base.push(0.45); ate.push(i); }
var atual = null;
gd.on('plotly_hover', function (ev) {
  var p = ev.points[0];
  if (p.curveNumber === hl) return;
  var chave = p.curveNumber + '-' + p.pointNumber;
  if (chave === atual) return;
  atual = chave;
  Plotly.restyle(gd, {'marker.opacity': ate.map(function () { return 0.12; })}, ate);
  Plotly.restyle(gd, {x: [[p.x]], y: [[p.y]],
                      'marker.line.color': [p.fullData.marker.color === 'red' ? 'red' : 'black']}, [hl]);
});
gd.on('plotly_unhover', function () {
  atual = null;
  Plotly.restyle(gd, {'marker.opacity': base}, ate);
  Plotly.restyle(gd, {x: [[null]], y: [[null]]}, [hl]);
});
"""


def main():
    ap = argparse.ArgumentParser(description="Mapa interativo (PCA) dos jogadores por posição.")
    ap.add_argument("entrada", nargs="?", default="resultados_posicoes/posicoes_previstas.csv",
                    help="CSV gerado pelo notebook (padrão: resultados_posicoes/posicoes_previstas.csv)")
    ap.add_argument("--busca", nargs="*", default=BUSCA_PADRAO, help="nomes (ou parte deles) para marcar com estrela")
    ap.add_argument("--saida", default=None, help="arquivo HTML de saída (padrão: jogadores_distribuidos.html ao lado da entrada)")
    ap.add_argument("--nao-abrir", action="store_true", help="não abre o navegador no final")
    args = ap.parse_args()

    entrada = Path(args.entrada)
    res, Z, pca, titulo = carregar(entrada)
    sel = buscar(res, args.busca)
    fig, n_pos = montar_figura(res, Z, pca, sel, titulo)

    saida = Path(args.saida) if args.saida else entrada.with_name("jogadores_distribuidos.html")
    fig.write_html(saida, include_plotlyjs="cdn", post_script=JS_HOVER.replace("__NPOS__", str(n_pos)))
    print(f"Mapa salvo em {saida.resolve()}")
    if not args.nao_abrir:
        webbrowser.open(saida.resolve().as_uri())


if __name__ == "__main__":
    main()
