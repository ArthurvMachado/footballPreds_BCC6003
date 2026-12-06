"""
Passo 2 - Features + treino com XGBoost + avaliacao.

Ideia: prever os gols do mandante e do visitante com dois regressores XGBoost
(objetivo Poisson) e transformar os gols esperados em probabilidades de
vitoria/empate/derrota.

Todas as features usam SO informacao disponivel antes do jogo:
  1. Forma recente do time (medias moveis exponenciais de xG, gols, chutes,
     PPDA etc. dos jogos anteriores - shift(1) garante que o jogo atual fica de fora).
  2. Rating Elo atualizado jogo a jogo.
  3. Forca do elenco: para cada jogador do elenco da temporada, usa o que ele
     produziu NA TEMPORADA ANTERIOR (em qualquer uma das 6 ligas, pois o ID do
     jogador no Understat e unico). Captura contratacoes e saidas.

Divisao temporal:
  treino  = 2015/16 a 2021/22  (2014/15 serve so de historico)
  validacao = 2022/23 (escolhe o numero de arvores)
  teste   = 2023/24 (nunca visto; o modelo final e retreinado com 2015-2022)

Uso:
    python 02_treinar_modelo.py <pasta_limpo> <pasta_saida>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import poisson
from sklearn.metrics import log_loss

TEMP_INICIO, TEMP_VALID, TEMP_TESTE = 2015, 2022, 2023


# --------------------------------------------------------------------------
# 1. Forma recente (medias moveis por time)
# --------------------------------------------------------------------------
def tabela_por_time(p: pd.DataFrame) -> pd.DataFrame:
    """Transforma cada jogo em duas linhas: uma do ponto de vista de cada time."""
    def lado(eu, ele, casa):
        d = pd.DataFrame({
            "id": p.id, "data": p.data, "temporada": p.temporada,
            "time": p[f"time_{eu}"], "casa": casa,
            "gols_pro": p[f"gols_{eu}"], "gols_contra": p[f"gols_{ele}"],
            "xg_pro": p[f"xg_{eu}"], "xg_contra": p[f"xg_{ele}"],
            "chutes_pro": p[f"chutes_{eu}"], "chutes_contra": p[f"chutes_{ele}"],
            "alvo_pro": p[f"alvo_{eu}"], "alvo_contra": p[f"alvo_{ele}"],
            "deep_pro": p[f"deep_{eu}"], "deep_contra": p[f"deep_{ele}"],
            "ppda": p[f"ppda_{eu}"].clip(upper=40),  # pressao: menor = pressiona mais
        })
        d["pontos"] = np.select(
            [d.gols_pro > d.gols_contra, d.gols_pro == d.gols_contra], [3, 1], 0)
        return d

    return pd.concat([lado("casa", "fora", 1), lado("fora", "casa", 0)]).sort_values(["time", "data"])


def forma_recente(t: pd.DataFrame) -> pd.DataFrame:
    metricas = ["gols_pro", "gols_contra", "xg_pro", "xg_contra", "chutes_pro",
                "chutes_contra", "alvo_pro", "alvo_contra", "deep_pro",
                "deep_contra", "ppda", "pontos"]
    g = t.groupby("time")
    out = t[["id", "time"]].copy()
    for m in metricas:
        anterior = g[m].shift(1)  # so jogos anteriores
        for span in (5, 20):
            out[f"{m}_ewm{span}"] = anterior.groupby(t.time).transform(
                lambda s: s.ewm(span=span, min_periods=3).mean())
    out["jogos_historico"] = g.cumcount()
    out["dias_descanso"] = g.data.diff().dt.days.clip(upper=30)
    return out


# --------------------------------------------------------------------------
# 2. Elo
# --------------------------------------------------------------------------
def calcular_elo(p: pd.DataFrame, k=20, vantagem_casa=60, inicial=1450) -> pd.DataFrame:
    elo, linhas = {}, []
    media_liga = {}
    for r in p.sort_values("data").itertuples():
        # time novo (promovido) entra um pouco abaixo da media da liga
        base = media_liga.get(r.liga, 1500) - 50
        ec, ef = elo.get(r.time_casa, base), elo.get(r.time_fora, base)
        linhas.append((r.id, ec, ef))
        esperado = 1 / (1 + 10 ** ((ef - ec - vantagem_casa) / 400))
        real = 1.0 if r.gols_casa > r.gols_fora else 0.5 if r.gols_casa == r.gols_fora else 0.0
        mult = np.log1p(abs(r.gols_casa - r.gols_fora)) + 1  # vitorias largas pesam mais
        delta = k * mult * (real - esperado)
        elo[r.time_casa], elo[r.time_fora] = ec + delta, ef - delta
        times_liga = [v for t, v in elo.items() if t in times_por_liga[r.liga]]
        media_liga[r.liga] = np.mean(times_liga)
    return pd.DataFrame(linhas, columns=["id", "elo_casa", "elo_fora"])


# --------------------------------------------------------------------------
# 3. Forca do elenco (temporada anterior de cada jogador)
# --------------------------------------------------------------------------
def forca_elenco(j: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por (temporada, time) com a producao previa do elenco.

    Observacao: o elenco vem da tabela de jogadores da temporada, que e o
    retrato do fim da temporada (inclui reforcos de janeiro). E um vazamento
    pequeno - so usamos QUEM esta no elenco, nunca os numeros da temporada atual.
    """
    # producao de cada jogador por temporada, somando todos os times/ligas
    tot = (j.drop_duplicates(["id", "temporada", "liga"])
             .groupby(["id", "temporada"])[["minutos", "npxG", "xA", "xGChain", "xGBuildup"]]
             .sum().reset_index())
    tot["temporada"] += 1  # vira "temporada anterior" da proxima
    tot = tot.rename(columns=lambda c: c if c in ("id", "temporada") else f"{c}_ant")

    # em que time o jogador estava na temporada anterior (para medir continuidade)
    time_ant = j[["id", "temporada", "time", "minutos"]].copy()
    time_ant["temporada"] += 1
    time_ant = time_ant.rename(columns={"time": "time_ant", "minutos": "min_mesmo_time"})

    el = j[["id", "temporada", "time"]].drop_duplicates().merge(tot, on=["id", "temporada"], how="left")
    el = el.merge(time_ant, left_on=["id", "temporada", "time"],
                  right_on=["id", "temporada", "time_ant"], how="left")

    def agrega(g):
        m = g.minutos_ant.fillna(0)
        tm = m.sum()
        # 14 jogadores com mais minutos na temporada anterior = "nucleo" do elenco
        top = g.nlargest(14, "minutos_ant")
        mt = top.minutos_ant.sum()
        return pd.Series({
            "elenco_npxg90": 90 * g.npxG_ant.sum() / tm if tm else np.nan,
            "elenco_xa90": 90 * g.xA_ant.sum() / tm if tm else np.nan,
            "elenco_xgchain90": 90 * g.xGChain_ant.sum() / tm if tm else np.nan,
            "elenco_xgbuildup90": 90 * g.xGBuildup_ant.sum() / tm if tm else np.nan,
            "nucleo_npxg_xa90": 90 * (top.npxG_ant.sum() + top.xA_ant.sum()) / mt if mt else np.nan,
            "elenco_min_ant": tm / 90,
            "continuidade": g.min_mesmo_time.fillna(0).sum() / tm if tm else np.nan,
            "n_sem_historico": g.minutos_ant.isna().sum(),
        })

    return el.groupby(["temporada", "time"]).apply(agrega, include_groups=False).reset_index()


# --------------------------------------------------------------------------
# Montagem da base de treino
# --------------------------------------------------------------------------
def montar_base(p, j):
    t = tabela_por_time(p)
    f = forma_recente(t)
    e = calcular_elo(p)
    el = forca_elenco(j)

    base = p.merge(e, on="id")
    for lado in ("casa", "fora"):
        fl = f.rename(columns=lambda c: c if c in ("id", "time") else f"{c}_{lado}")
        base = base.merge(fl, left_on=["id", f"time_{lado}"], right_on=["id", "time"]).drop(columns="time")
        ell = el.rename(columns=lambda c: c if c in ("temporada", "time") else f"{c}_{lado}")
        base = base.merge(ell, left_on=["temporada", f"time_{lado}"],
                          right_on=["temporada", "time"], how="left").drop(columns="time")

    base["elo_dif"] = base.elo_casa - base.elo_fora
    for c in ["xg_pro_ewm20", "xg_contra_ewm20", "elenco_npxg90", "nucleo_npxg_xa90", "pontos_ewm20"]:
        base[f"{c}_dif"] = base[f"{c}_casa"] - base[f"{c}_fora"]
    base["liga_cod"] = base.liga.astype("category").cat.codes
    return base


def colunas_features(base):
    excluir = {"id", "liga", "temporada", "data", "time_casa", "time_fora",
               "gols_casa", "gols_fora", "xg_casa", "xg_fora", "chutes_casa",
               "chutes_fora", "alvo_casa", "alvo_fora", "deep_casa", "deep_fora",
               "ppda_casa", "ppda_fora", "us_prob_casa", "us_prob_empate", "us_prob_fora"}
    return [c for c in base.columns if c not in excluir]


# --------------------------------------------------------------------------
# Modelo
# --------------------------------------------------------------------------
PARAMS = dict(objective="count:poisson", learning_rate=0.03, max_depth=3,
              min_child_weight=10, subsample=0.8, colsample_bytree=0.7,
              reg_lambda=5, n_jobs=4)


def probs_1x2(lc, lf, max_gols=10):
    g = np.arange(max_gols + 1)
    pc = poisson.pmf(g[None, :], lc[:, None])
    pf = poisson.pmf(g[None, :], lf[:, None])
    m = pc[:, :, None] * pf[:, None, :]
    casa = np.tril(np.ones((len(g), len(g))), -1)  # gols_casa > gols_fora
    return np.stack([(m * casa).sum((1, 2)),
                     np.trace(m, axis1=1, axis2=2),
                     (m * casa.T).sum((1, 2))], axis=1)


def resultado(df):
    return np.select([df.gols_casa > df.gols_fora, df.gols_casa == df.gols_fora], [0, 1], 2)


def avaliar(nome, prob, y, gols_prev=None, gols_real=None):
    prob = prob / prob.sum(1, keepdims=True)
    linha = {"modelo": nome,
             "log_loss": log_loss(y, prob, labels=[0, 1, 2]),
             "brier": np.mean(np.sum((prob - np.eye(3)[y]) ** 2, 1)),
             "acerto_1x2": np.mean(prob.argmax(1) == y)}
    if gols_prev is not None:
        linha["rmse_gols"] = np.sqrt(np.mean((gols_prev - gols_real) ** 2))
    return linha


NOMES = ["Vitoria casa", "Empate", "Vitoria fora"]


def acerto_por_resultado(prob, y):
    """Detalha o acerto separado por tipo de resultado.

    - recall:    dos jogos que REALMENTE terminaram assim, quantos o modelo acertou
    - precisao:  quando o modelo PREVIU esse resultado, quantas vezes acertou
    """
    prev = prob.argmax(1)
    linhas = []
    for k, nome in enumerate(NOMES):
        reais, previstos = (y == k), (prev == k)
        acertos = (reais & previstos).sum()
        linhas.append({
            "resultado": nome,
            "jogos_reais": int(reais.sum()),
            "vezes_previsto": int(previstos.sum()),
            "acertos": int(acertos),
            "recall": acertos / reais.sum() if reais.sum() else np.nan,
            "precisao": acertos / previstos.sum() if previstos.sum() else np.nan,
            "prob_media_prevista": prob[:, k].mean(),
        })
    return pd.DataFrame(linhas)


def matriz_confusao(prob, y):
    m = pd.crosstab(pd.Series(y, name="real").map(dict(enumerate(NOMES))),
                    pd.Series(prob.argmax(1), name="previsto").map(dict(enumerate(NOMES))))
    return m.reindex(index=NOMES, columns=NOMES, fill_value=0)


def main(origem: Path, destino: Path):
    destino.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(origem / "partidas.csv", parse_dates=["data"])
    j = pd.read_csv(origem / "jogadores.csv")
    global times_por_liga
    times_por_liga = p.groupby("liga").time_casa.agg(set).to_dict()

    base = montar_base(p, j)
    feats = colunas_features(base)
    print(f"{len(base):,} jogos | {len(feats)} features")

    treino = base[(base.temporada >= TEMP_INICIO) & (base.temporada < TEMP_VALID)]
    valid = base[base.temporada == TEMP_VALID]
    teste = base[base.temporada == TEMP_TESTE]
    treino_final = base[(base.temporada >= TEMP_INICIO) & (base.temporada < TEMP_TESTE)]

    modelos, previsoes = {}, {}
    for alvo in ("gols_casa", "gols_fora"):
        # 1) escolhe o numero de arvores na validacao
        m = xgb.XGBRegressor(n_estimators=3000, early_stopping_rounds=100, **PARAMS)
        m.fit(treino[feats], treino[alvo], eval_set=[(valid[feats], valid[alvo])], verbose=False)
        n = m.best_iteration + 1
        # 2) retreina com treino + validacao e preve o teste
        mf = xgb.XGBRegressor(n_estimators=n, **PARAMS).fit(treino_final[feats], treino_final[alvo])
        modelos[alvo], previsoes[alvo] = mf, mf.predict(teste[feats])
        print(f"{alvo}: {n} arvores")

    y = resultado(teste)
    prob = probs_1x2(previsoes["gols_casa"], previsoes["gols_fora"])
    gols_prev = np.concatenate([previsoes["gols_casa"], previsoes["gols_fora"]])
    gols_real = np.concatenate([teste.gols_casa, teste.gols_fora])

    # Baselines
    freq = np.bincount(resultado(treino_final), minlength=3) / len(treino_final)
    so_elo = ["elo_casa", "elo_fora", "elo_dif", "liga_cod"]
    pe = {}
    for alvo in ("gols_casa", "gols_fora"):
        pe[alvo] = xgb.XGBRegressor(n_estimators=300, **PARAMS).fit(
            treino_final[so_elo], treino_final[alvo]).predict(teste[so_elo])
    prob_elo = probs_1x2(pe["gols_casa"], pe["gols_fora"])
    prob_us = teste[["us_prob_casa", "us_prob_empate", "us_prob_fora"]].to_numpy()

    res = pd.DataFrame([
        avaliar("Frequencia historica (chute fixo)", np.tile(freq, (len(teste), 1)), y),
        avaliar("So Elo", prob_elo, y),
        avaliar("XGBoost completo", prob, y, gols_prev, gols_real),
        avaliar("[referencia] Understat (usa xG do proprio jogo)", prob_us, y),
    ])
    print(f"\nTeste: temporada {TEMP_TESTE}/{TEMP_TESTE + 1 - 2000} ({len(teste)} jogos)")
    print(res.round(4).to_string(index=False))

    # Acerto separado por resultado (casa / empate / fora)
    por_res = acerto_por_resultado(prob, y)
    print("\nAcerto por tipo de resultado (XGBoost completo):")
    print(por_res.round(3).to_string(index=False))
    print("\nMatriz de confusao (linhas = real, colunas = previsto):")
    print(matriz_confusao(prob, y).to_string())
    por_res.to_csv(destino / "acerto_por_resultado.csv", index=False)

    # Por liga
    tl = teste.assign(y=y)
    por_liga = []
    for liga, idx in tl.groupby("liga").groups.items():
        i = tl.index.get_indexer(idx)
        por_liga.append({"liga": liga, **{k: v for k, v in avaliar("", prob[i], y[i]).items() if k != "modelo"}})
    print("\nPor liga (XGBoost completo):")
    print(pd.DataFrame(por_liga).round(4).to_string(index=False))

    # Importancia (ganho medio) somando os dois modelos
    imp = sum(pd.Series(modelos[a].get_booster().get_score(importance_type="gain")) for a in modelos)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    print("\nFeatures mais importantes:")
    print(imp.head(15).round(3).to_string())

    # Salva previsoes do teste
    saida = teste[["data", "liga", "time_casa", "time_fora", "gols_casa", "gols_fora"]].copy()
    saida["gols_prev_casa"] = previsoes["gols_casa"].round(2)
    saida["gols_prev_fora"] = previsoes["gols_fora"].round(2)
    saida[["prob_casa", "prob_empate", "prob_fora"]] = prob.round(3)
    saida.to_csv(destino / "previsoes_teste.csv", index=False)
    res.to_csv(destino / "metricas.csv", index=False)
    imp.rename("importancia").to_csv(destino / "importancia_features.csv")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))