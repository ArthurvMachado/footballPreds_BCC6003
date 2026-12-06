"""
Passo 3 - Planilha detalhada das previsoes da temporada de teste.

Retreina o modelo do passo 2 (mesmos dados e parametros), pega as previsoes de
2023/24 e monta um .xlsx em que os resumos sao FORMULAS sobre a aba
"Previsoes" - se voce editar ou filtrar os dados, tudo se recalcula.

Uso:
    python 03_planilha_previsoes.py <pasta_limpo> <arquivo_saida.xlsx>
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import poisson
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter as L
from openpyxl.worksheet.table import Table, TableStyleInfo

AQUI = Path(__file__).parent
spec = importlib.util.spec_from_file_location("modelo", AQUI / "02_treinar_modelo.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

LIGAS = {"EPL": "Premier League", "La_Liga": "La Liga", "Serie_A": "Serie A",
         "Bundesliga": "Bundesliga", "Ligue_1": "Ligue 1", "RFPL": "Russia (RFPL)"}
RES = ["Vitória casa", "Empate", "Vitória fora"]
CINZA = PatternFill("solid", fgColor="F3F3F3")
NEG = Font(bold=True)
TIT = Font(bold=True, size=13)
PCT, PCT1, DEC3, DEC2 = "0%", "0.0%", "0.000", "0.00"


# --------------------------------------------------------------------------
# Previsoes
# --------------------------------------------------------------------------
def gerar_previsoes(origem):
    p = pd.read_csv(origem / "partidas.csv", parse_dates=["data"])
    j = pd.read_csv(origem / "jogadores.csv")
    M.times_por_liga = p.groupby("liga").time_casa.agg(set).to_dict()
    base = M.montar_base(p, j)
    feats = M.colunas_features(base)
    treino = base[(base.temporada >= M.TEMP_INICIO) & (base.temporada < M.TEMP_VALID)]
    valid = base[base.temporada == M.TEMP_VALID]
    final = base[(base.temporada >= M.TEMP_INICIO) & (base.temporada < M.TEMP_TESTE)]
    teste = base[base.temporada == M.TEMP_TESTE].copy()
    for alvo in ("gols_casa", "gols_fora"):
        m = xgb.XGBRegressor(n_estimators=3000, early_stopping_rounds=100, **M.PARAMS)
        m.fit(treino[feats], treino[alvo], eval_set=[(valid[feats], valid[alvo])], verbose=False)
        mf = xgb.XGBRegressor(n_estimators=m.best_iteration + 1, **M.PARAMS).fit(final[feats], final[alvo])
        teste[f"prev_{alvo}"] = mf.predict(teste[feats])
    prob = M.probs_1x2(teste.prev_gols_casa.values, teste.prev_gols_fora.values)
    prob = prob / prob.sum(1, keepdims=True)
    teste[["p_casa", "p_empate", "p_fora"]] = prob

    # placar mais provavel
    g = np.arange(8)
    pc = poisson.pmf(g[None, :], teste.prev_gols_casa.values[:, None])
    pf = poisson.pmf(g[None, :], teste.prev_gols_fora.values[:, None])
    mat = pc[:, :, None] * pf[:, None, :]
    idx = mat.reshape(len(teste), -1).argmax(1)
    teste["placar_prov"] = [f"{i // 8}-{i % 8}" for i in idx]
    teste["p_placar"] = mat.reshape(len(teste), -1).max(1)
    return teste.sort_values(["data", "liga"]).reset_index(drop=True)


# --------------------------------------------------------------------------
# Helpers de formatacao
# --------------------------------------------------------------------------
def cabecalho(ws, linha, col, nomes):
    for k, n in enumerate(nomes):
        c = ws.cell(linha, col + k, n)
        c.fill, c.font = CINZA, NEG
        c.alignment = Alignment(wrap_text=True, vertical="top")


def tabela(ws, nome, ref):
    t = Table(displayName=nome, ref=ref)
    t.tableStyleInfo = TableStyleInfo(name="TableStyleLight1", showRowStripes=False)
    ws.add_table(t)


def fmt(ws, rng, f):
    for linha in ws[rng]:
        for c in linha:
            c.number_format = f


def larguras(ws, d):
    for col, w in d.items():
        ws.column_dimensions[col].width = w


# --------------------------------------------------------------------------
# Abas
# --------------------------------------------------------------------------
P = "'Previsões'!"  # prefixo das formulas


def aba_previsoes(wb, df):
    ws = wb.create_sheet("Previsões")
    cols = ["Data", "Liga", "Mandante", "Visitante", "Gols casa", "Gols fora",
            "Placar real", "Resultado real", "Gols prev. casa", "Gols prev. fora",
            "Prob. casa", "Prob. empate", "Prob. fora", "Previsão", "Confiança",
            "Acertou?", "Prob. do resultado real", "Perda log (jogo)", "Brier (jogo)",
            "Placar mais provável", "Prob. do placar", "Acertou placar?", "Mês"]
    cabecalho(ws, 1, 1, cols)
    n = len(df)
    for i, r in enumerate(df.itertuples(), start=2):
        ws.append([
            r.data.to_pydatetime().date(), LIGAS[r.liga], r.time_casa, r.time_fora,
            int(r.gols_casa), int(r.gols_fora), f"{int(r.gols_casa)}-{int(r.gols_fora)}",
            f'=IF(E{i}>F{i},"Vitória casa",IF(E{i}=F{i},"Empate","Vitória fora"))',
            round(float(r.prev_gols_casa), 3), round(float(r.prev_gols_fora), 3),
            float(r.p_casa), float(r.p_empate), float(r.p_fora),
            f'=IF(AND(K{i}>=L{i},K{i}>=M{i}),"Vitória casa",IF(M{i}>=L{i},"Vitória fora","Empate"))',
            f"=MAX(K{i}:M{i})",
            f'=IF(N{i}=H{i},"Sim","Não")',
            f'=IF(H{i}="Vitória casa",K{i},IF(H{i}="Empate",L{i},M{i}))',
            f"=-LN(Q{i})",
            f'=(K{i}-IF(H{i}="Vitória casa",1,0))^2+(L{i}-IF(H{i}="Empate",1,0))^2+(M{i}-IF(H{i}="Vitória fora",1,0))^2',
            r.placar_prov, round(float(r.p_placar), 4),
            f'=IF(T{i}=G{i},"Sim","Não")',
            r.data.strftime("%Y-%m"),
        ])
    ult = n + 1
    fmt(ws, f"A2:A{ult}", "dd/mm/yyyy")
    fmt(ws, f"G2:G{ult}", "@")
    fmt(ws, f"T2:T{ult}", "@")
    fmt(ws, f"I2:J{ult}", DEC2)
    fmt(ws, f"K2:M{ult}", PCT1)
    fmt(ws, f"O2:O{ult}", PCT1)
    fmt(ws, f"Q2:Q{ult}", PCT1)
    fmt(ws, f"R2:S{ult}", DEC3)
    fmt(ws, f"U2:U{ult}", PCT1)
    tabela(ws, "Previsoes", f"A1:W{ult}")
    ws.freeze_panes = "E2"
    larguras(ws, {"A": 11, "B": 15, "C": 22, "D": 22, "E": 9, "F": 9, "G": 9, "H": 14,
                  "I": 10, "J": 10, "K": 9, "L": 9, "M": 9, "N": 14, "O": 11, "P": 9,
                  "Q": 12, "R": 10, "S": 10, "T": 11, "U": 10, "V": 10, "W": 9})
    return ult


def rng(col, ult):
    return f"{P}${col}$2:${col}${ult}"


def aba_resumo(wb, ult, metricas):
    ws = wb.active
    ws.title = "Resumo"
    ws.sheet_view.showGridLines = False
    larguras(ws, {"A": 3, "B": 30, "C": 14, "D": 14, "E": 14, "F": 14, "G": 14,
                  "H": 14, "I": 14, "J": 14, "K": 14})
    H, N, Pc, K, Lc, Mc, R, S, V = (rng(c, ult) for c in "HNPKLMRSV")

    ws["B2"] = "Previsões do modelo XGBoost – temporada de teste 2023/24"
    ws["B2"].font = Font(bold=True, size=15)
    ws["B3"] = ("Modelo treinado com 2015/16–2022/23 e testado em jogos que nunca viu. "
                "Todos os números abaixo são fórmulas sobre a aba Previsões.")

    # Indicadores principais
    kpis = [
        ("Jogos no teste", f"=COUNTA({H})", "0"),
        ("Acertos 1X2", f'=COUNTIF({Pc},"Sim")', "0"),
        ("Taxa de acerto 1X2", "=C7/C6", PCT1),
        ("Log-loss médio (menor = melhor)", f"=AVERAGE({R})", DEC3),
        ("Brier médio (menor = melhor)", f"=AVERAGE({S})", DEC3),
        ("Confiança média da previsão", f"=AVERAGE({rng('O', ult)})", PCT1),
        ("Acerto do placar exato", f'=COUNTIF({rng("V", ult)},"Sim")/C6', PCT1),
        ("Acerto se chutasse sempre 'Vitória casa'", f'=COUNTIF({H},"Vitória casa")/C6', PCT1),
    ]
    ws["B5"] = "Indicadores principais"
    ws["B5"].font = TIT
    for k, (rot, f, nf) in enumerate(kpis):
        ws.cell(6 + k, 2, rot)
        c = ws.cell(6 + k, 3, f)
        c.number_format, c.font = nf, NEG

    # Distribuicao previsto x real
    lin = 16
    ws.cell(lin - 1, 2, "Quantas vezes cada resultado foi previsto x quantas vezes aconteceu").font = TIT
    cab = ["Resultado", "Vezes previsto", "% das previsões", "Vezes que aconteceu",
           "% real", "Diferença (pp)", "Acertos", "Recall (dos reais, quantos acertou)",
           "Precisão (quando previu, quanto acertou)", "Prob. média dada pelo modelo"]
    cabecalho(ws, lin, 2, cab)
    probcol = {"Vitória casa": K, "Empate": Lc, "Vitória fora": Mc}
    for k, res in enumerate(RES):
        i = lin + 1 + k
        ws.cell(i, 2, res)
        ws.cell(i, 3, f'=COUNTIF({N},B{i})')
        ws.cell(i, 4, f"=C{i}/$C$6").number_format = PCT1
        ws.cell(i, 5, f'=COUNTIF({H},B{i})')
        ws.cell(i, 6, f"=E{i}/$C$6").number_format = PCT1
        ws.cell(i, 7, f"=(D{i}-F{i})*100").number_format = "+0.0;-0.0;0.0"
        ws.cell(i, 8, f'=COUNTIFS({N},B{i},{Pc},"Sim")')
        ws.cell(i, 9, f"=IF(E{i}=0,\"\",H{i}/E{i})").number_format = PCT1
        ws.cell(i, 10, f"=IF(C{i}=0,\"–\",H{i}/C{i})").number_format = PCT1
        ws.cell(i, 11, f"=AVERAGE({probcol[res]})").number_format = PCT1
    t = lin + 4
    ws.cell(t, 2, "Total")
    for c in (3, 5, 8):
        ws.cell(t, c, f"=SUM({L(c)}{lin + 1}:{L(c)}{lin + 3})")
    for c in (4, 6):
        ws.cell(t, c, f"=SUM({L(c)}{lin + 1}:{L(c)}{lin + 3})").number_format = PCT1
    ws.cell(t, 9, f"=H{t}/E{t}").number_format = PCT1
    ws.cell(t, 10, f"=H{t}/C{t}").number_format = PCT1
    ws.cell(t, 11, f"=SUM(K{lin + 1}:K{lin + 3})").number_format = PCT1
    for c in range(2, 12):
        ws.cell(t, c).font = NEG
    tabela(ws, "Distribuicao", f"B{lin}:K{t}")
    ws.tables["Distribuicao"].totalsRowCount = 1
    ws.row_dimensions[lin].height = 45

    # Comparacao de modelos (valores fixos do passo 2)
    lin = t + 3
    ws.cell(lin - 1, 2, "Comparação com outros modelos (mesmos 1.992 jogos)").font = TIT
    cabecalho(ws, lin, 2, ["Modelo", "Log-loss", "Brier", "Acerto 1X2"])
    for k, r in enumerate(metricas.itertuples()):
        i = lin + 1 + k
        ws.cell(i, 2, r.modelo)
        ws.cell(i, 3, round(r.log_loss, 4)).number_format = "0.0000"
        ws.cell(i, 4, round(r.brier, 4)).number_format = "0.0000"
        ws.cell(i, 5, round(r.acerto_1x2, 4)).number_format = PCT1
    tabela(ws, "Modelos", f"B{lin}:E{lin + len(metricas)}")
    nota = lin + len(metricas) + 1
    ws.cell(nota, 2, "O Understat calcula a previsão dele com o xG do próprio jogo (depois do "
            "apito), por isso não é uma comparação justa – serve só como teto de referência.").font = Font(italic=True, color="666666")


def aba_matriz(wb, ult):
    ws = wb.create_sheet("Matriz de confusão")
    ws.sheet_view.showGridLines = False
    larguras(ws, {"A": 3, "B": 26, "C": 15, "D": 15, "E": 15, "F": 12, "G": 15})
    H, N = rng("H", ult), rng("N", ult)
    ws["B2"] = "Matriz de confusão – linhas: o que aconteceu; colunas: o que o modelo previu"
    ws["B2"].font = TIT
    cabecalho(ws, 4, 2, ["Real \\ Previsto"] + RES + ["Total real", "% acerto da linha"])
    for k, real in enumerate(RES):
        i = 5 + k
        ws.cell(i, 2, real).font = NEG
        for j, prev in enumerate(RES):
            ws.cell(i, 3 + j, f'=COUNTIFS({H},"{real}",{N},"{prev}")')
        ws.cell(i, 6, f"=SUM(C{i}:E{i})")
        ws.cell(i, 7, f"=IF(F{i}=0,\"\",{L(3 + k)}{i}/F{i})").number_format = PCT1
    ws.cell(8, 2, "Total previsto").font = NEG
    for c in range(3, 7):
        ws.cell(8, c, f"=SUM({L(c)}5:{L(c)}7)").font = NEG
    tabela(ws, "Matriz", "B4:G8")
    ws.tables["Matriz"].totalsRowCount = 1

    ws["B11"] = "Mesma matriz em % de todos os jogos"
    ws["B11"].font = TIT
    cabecalho(ws, 12, 2, ["Real \\ Previsto"] + RES)
    for k, real in enumerate(RES):
        i = 13 + k
        ws.cell(i, 2, real).font = NEG
        for j in range(3):
            ws.cell(i, 3 + j, f"={L(3 + j)}{5 + k}/$F$8").number_format = PCT1
    tabela(ws, "MatrizPct", "B12:E15")
    ws["B17"] = ("Leitura: a diagonal são os acertos. A coluna Empate fica vazia porque o empate "
                 "quase nunca é o resultado mais provável de um jogo.")
    ws["B17"].font = Font(italic=True, color="666666")


def aba_por_grupo(wb, ult, nome, titulo, col_chave, chaves, rotulo, tabnome, extra_note=None,
                  ou_coluna=None):
    """Tabela de desempenho agrupada (liga, mes, time...)."""
    ws = wb.create_sheet(nome)
    larguras(ws, {"A": 24, "B": 9, "C": 9, "D": 10, "E": 10, "F": 10, "G": 11, "H": 10,
                  "I": 10, "J": 11, "K": 10, "L": 10, "M": 10, "N": 10})
    ws["A1"] = titulo
    ws["A1"].font = TIT
    if extra_note:
        ws["A2"] = extra_note
        ws["A2"].font = Font(italic=True, color="666666")
    lin = 4
    cab = [rotulo, "Jogos", "Acertos", "Acerto %", "Log-loss", "Brier",
           "Previu casa", "Previu empate", "Previu fora",
           "Real casa", "Real empate", "Real fora",
           "Prob. média empate", "Empates reais %"]
    cabecalho(ws, lin, 1, cab)
    ws.row_dimensions[lin].height = 32
    C = rng(col_chave, ult)
    H, N, Pc, R, S, Lp = (rng(c, ult) for c in "HNPRSL")

    def cond(i):
        return f"{C},$A{i}"

    for k, ch in enumerate(chaves):
        i = lin + 1 + k
        ws.cell(i, 1, ch)
        if ou_coluna:  # time: conta como mandante OU visitante
            C2 = rng(ou_coluna, ult)
            cnt = lambda extra="": f"COUNTIFS({C},$A{i}{extra})+COUNTIFS({C2},$A{i}{extra})"
            som = lambda col: f"(SUMIFS({col},{C},$A{i})+SUMIFS({col},{C2},$A{i}))"
            ws.cell(i, 2, f"={cnt()}")
            ws.cell(i, 3, f'={cnt(f",{Pc},\"Sim\"")}')
            ws.cell(i, 5, f"={som(R)}/B{i}").number_format = DEC3
            ws.cell(i, 6, f"={som(S)}/B{i}").number_format = DEC3
            for j, res in enumerate(RES):
                ws.cell(i, 7 + j, f'={cnt(f",{N},\"{res}\"")}')
                ws.cell(i, 10 + j, f'={cnt(f",{H},\"{res}\"")}')
            ws.cell(i, 13, f"={som(Lp)}/B{i}").number_format = PCT1
        else:
            ws.cell(i, 2, f"=COUNTIFS({cond(i)})")
            ws.cell(i, 3, f'=COUNTIFS({cond(i)},{Pc},"Sim")')
            ws.cell(i, 5, f"=AVERAGEIFS({R},{cond(i)})").number_format = DEC3
            ws.cell(i, 6, f"=AVERAGEIFS({S},{cond(i)})").number_format = DEC3
            for j, res in enumerate(RES):
                ws.cell(i, 7 + j, f'=COUNTIFS({cond(i)},{N},"{res}")')
                ws.cell(i, 10 + j, f'=COUNTIFS({cond(i)},{H},"{res}")')
            ws.cell(i, 13, f"=AVERAGEIFS({Lp},{cond(i)})").number_format = PCT1
        ws.cell(i, 4, f"=C{i}/B{i}").number_format = PCT1
        ws.cell(i, 14, f"=K{i}/B{i}").number_format = PCT1
    fim = lin + len(chaves)
    tabela(ws, tabnome, f"A{lin}:N{fim}")
    ws.freeze_panes = f"B{lin + 1}"
    return ws


def aba_faixas(wb, ult):
    """Acerto por faixa de confianca + calibracao por resultado."""
    ws = wb.create_sheet("Confiança e calibração")
    ws.sheet_view.showGridLines = False
    larguras(ws, {"A": 3, "B": 16, "C": 10, "D": 10, "E": 11, "F": 14, "G": 14})
    O, Pc, H = rng("O", ult), rng("P", ult), rng("H", ult)

    ws["B2"] = "Acerto por faixa de confiança (probabilidade do resultado previsto)"
    ws["B2"].font = TIT
    ws["B3"] = "Se o modelo está bem calibrado, o acerto de cada faixa fica perto da confiança média."
    ws["B3"].font = Font(italic=True, color="666666")
    faixas = [(0.33, 0.40), (0.40, 0.45), (0.45, 0.50), (0.50, 0.55), (0.55, 0.60),
              (0.60, 0.70), (0.70, 0.80), (0.80, 1.01)]
    cabecalho(ws, 5, 2, ["Faixa", "Jogos", "Acertos", "Acerto %", "Confiança média", "Diferença (pp)"])
    for k, (a, b) in enumerate(faixas):
        i = 6 + k
        ws.cell(i, 2, f"{a:.0%} a {min(b, 1):.0%}")
        crit = f'{O},">={a}",{O},"<{b}"'
        ws.cell(i, 3, f"=COUNTIFS({crit})")
        ws.cell(i, 4, f'=COUNTIFS({crit},{Pc},"Sim")')
        ws.cell(i, 5, f'=IF(C{i}=0,"",D{i}/C{i})').number_format = PCT1
        ws.cell(i, 6, f'=IF(C{i}=0,"",AVERAGEIFS({O},{crit}))').number_format = PCT1
        ws.cell(i, 7, f'=IF(C{i}=0,"",(E{i}-F{i})*100)').number_format = "+0.0;-0.0;0.0"
    fim = 5 + len(faixas)
    tabela(ws, "Confianca", f"B5:G{fim}")

    # Calibracao por resultado
    lin = fim + 4
    ws.cell(lin - 2, 2, "Calibração: probabilidade prevista x frequência real, por resultado").font = TIT
    ws.cell(lin - 1, 2, "Ex.: nos jogos em que o modelo deu 40–50% de vitória da casa, quantas "
            "vezes a casa venceu de fato?").font = Font(italic=True, color="666666")
    bins = [(0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .7), (.7, .8), (.8, 1.01)]
    col_prob = {"Vitória casa": "K", "Empate": "L", "Vitória fora": "M"}
    cab = ["Faixa de prob."]
    for res in RES:
        cab += [f"{res}: jogos", f"{res}: prob. média", f"{res}: freq. real"]
    cabecalho(ws, lin, 2, cab)
    ws.row_dimensions[lin].height = 45
    for c in range(3, 12):
        ws.column_dimensions[L(c)].width = 13
    for k, (a, b) in enumerate(bins):
        i = lin + 1 + k
        ws.cell(i, 2, f"{a:.0%} a {min(b, 1):.0%}")
        for j, res in enumerate(RES):
            pc = rng(col_prob[res], ult)
            crit = f'{pc},">={a}",{pc},"<{b}"'
            c0 = 3 + 3 * j
            ws.cell(i, c0, f"=COUNTIFS({crit})")
            ws.cell(i, c0 + 1, f'=IF({L(c0)}{i}=0,"",AVERAGEIFS({pc},{crit}))').number_format = PCT1
            ws.cell(i, c0 + 2, f'=IF({L(c0)}{i}=0,"",COUNTIFS({crit},{H},"{res}")/{L(c0)}{i})').number_format = PCT1
    tabela(ws, "Calibracao", f"B{lin}:K{lin + len(bins)}")


def aba_placares(wb, ult, df):
    ws = wb.create_sheet("Placares")
    ws.sheet_view.showGridLines = False
    larguras(ws, {"A": 3, "B": 12, "C": 16, "D": 16, "E": 14, "F": 14})
    G, T, V = rng("G", ult), rng("T", ult), rng("V", ult)
    ws["B2"] = "Placar mais provável previsto x placares que aconteceram"
    ws["B2"].font = TIT
    placares = sorted(set(df.placar_prov) | set(f"{a}-{b}" for a, b in zip(df.gols_casa, df.gols_fora)),
                      key=lambda s: (-((df.gols_casa.astype(str) + "-" + df.gols_fora.astype(str)) == s).sum(), s))[:15]
    cabecalho(ws, 4, 2, ["Placar", "Vezes previsto", "Vezes que aconteceu", "% real", "Acertos exatos"])
    for k, s in enumerate(placares):
        i = 5 + k
        ws.cell(i, 2, s)
        ws.cell(i, 3, f"=COUNTIF({T},B{i})")
        ws.cell(i, 4, f"=COUNTIF({G},B{i})")
        ws.cell(i, 5, f"=D{i}/COUNTA({G})").number_format = PCT1
        ws.cell(i, 6, f'=COUNTIFS({T},B{i},{V},"Sim")')
    tabela(ws, "Placares", f"B4:F{4 + len(placares)}")
    ws.cell(6 + len(placares), 2, "Os 15 placares mais comuns na temporada. O modelo tende a "
            "prever sempre 1-0 ou 1-1, os placares mais prováveis isoladamente.").font = Font(italic=True, color="666666")


def main(origem, saida):
    df = gerar_previsoes(origem)
    metricas = pd.read_csv(AQUI / "resultados" / "metricas.csv")
    metricas.modelo = metricas.modelo.replace({
        "Frequencia historica (chute fixo)": "Frequência histórica (chute fixo)",
        "So Elo": "Só Elo",
        "[referencia] Understat (usa xG do proprio jogo)": "[referência] Understat (usa xG do próprio jogo)"})

    wb = Workbook()
    ult = len(df) + 1
    aba_resumo(wb, ult, metricas)
    aba_matriz(wb, ult)
    aba_faixas(wb, ult)
    aba_por_grupo(wb, ult, "Por liga", "Desempenho por liga", "B", list(LIGAS.values()), "Liga", "PorLiga")
    meses = sorted(df.data.dt.strftime("%Y-%m").unique())
    aba_por_grupo(wb, ult, "Por mês", "Desempenho por mês (o começo da temporada tem menos histórico)",
                  "W", meses, "Mês", "PorMes")
    times = sorted(set(df.time_casa) | set(df.time_fora))
    aba_por_grupo(wb, ult, "Por time", "Desempenho por time (jogos como mandante + visitante)",
                  "C", times, "Time", "PorTime", ou_coluna="D",
                  extra_note="Clique no filtro do cabeçalho para ordenar por acerto, log-loss etc.")
    aba_placares(wb, ult, df)
    aba_previsoes(wb, df)
    wb.save(saida)

    # numeros de conferencia (calculados em Python)
    y = M.resultado(df)
    prev = df[["p_casa", "p_empate", "p_fora"]].values.argmax(1)
    print("jogos", len(df), "acerto", round((prev == y).mean(), 4),
          "previstos", np.bincount(prev, minlength=3), "reais", np.bincount(y, minlength=3),
          "placar exato", round((df.placar_prov == df.gols_casa.astype(int).astype(str) + "-" + df.gols_fora.astype(int).astype(str)).mean(), 4),
          "logloss", round(-np.log(df[["p_casa", "p_empate", "p_fora"]].values[np.arange(len(df)), y]).mean(), 4))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
