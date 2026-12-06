"""
Passo 1 - Limpeza dos dados do Understat.

Le as pastas de cada liga (match_info, shot_data, player), corrige os problemas
encontrados e salva 3 arquivos limpos e padronizados:

    limpo/partidas.csv   - uma linha por jogo
    limpo/chutes.csv     - uma linha por chute
    limpo/jogadores.csv  - uma linha por jogador por time por temporada

Problemas corrigidos:
  * Separador misto: alguns CSVs usam ';' e outros ','.
  * Numeros multiplicados por 1000 (ex.: 0.765 -> 765) em EPL, La Liga e
    Bundesliga, causados por abrir/salvar no Excel em portugues. Afeta valores
    com exatamente 3 casas decimais. Como xG, probabilidades e coordenadas nunca
    passam de 1 (ou de 10, no caso do xG de um jogo), basta dividir por 1000.

Uso:
    python 01_limpar_understat.py <pasta_understats> <pasta_saida>
"""
import sys
from pathlib import Path

import pandas as pd

LIGAS = ["EPL", "La_Liga", "Serie_A", "Bundesliga", "Ligue_1", "RFPL"]


def ler_csv(caminho: Path) -> pd.DataFrame:
    """Detecta o separador pelo cabecalho e le o arquivo."""
    with open(caminho, encoding="utf-8") as f:
        cab = f.readline()
    sep = ";" if cab.count(";") > cab.count(",") else ","
    return pd.read_csv(caminho, sep=sep, index_col=0, low_memory=False)


def corrigir_mil(s: pd.Series, limite: float) -> pd.Series:
    """Divide por 1000 os valores acima do limite fisicamente possivel."""
    return s.where(s <= limite, s / 1000)


def main(origem: Path, destino: Path) -> None:
    destino.mkdir(parents=True, exist_ok=True)
    partidas, chutes, jogadores = [], [], []

    for liga in LIGAS:
        pasta = origem / liga

        # ---------- partidas ----------
        mi = ler_csv(pasta / "match_info.csv")
        mi = mi.rename(columns={
            "team_h": "time_casa", "team_a": "time_fora",
            "h_goals": "gols_casa", "a_goals": "gols_fora",
            "h_xg": "xg_casa", "a_xg": "xg_fora",
            "h_shot": "chutes_casa", "a_shot": "chutes_fora",
            "h_shotOnTarget": "alvo_casa", "a_shotOnTarget": "alvo_fora",
            "h_deep": "deep_casa", "a_deep": "deep_fora",
            "h_ppda": "ppda_casa", "a_ppda": "ppda_fora",
            "h_w": "us_prob_casa", "h_d": "us_prob_empate", "h_l": "us_prob_fora",
            "season": "temporada", "date": "data",
        })
        for c in ["xg_casa", "xg_fora"]:
            mi[c] = corrigir_mil(mi[c], 10)
        for c in ["us_prob_casa", "us_prob_empate", "us_prob_fora"]:
            mi[c] = corrigir_mil(mi[c], 1)
        mi["liga"] = liga
        mi["data"] = pd.to_datetime(mi["data"])
        partidas.append(mi[[
            "id", "liga", "temporada", "data", "time_casa", "time_fora",
            "gols_casa", "gols_fora", "xg_casa", "xg_fora",
            "chutes_casa", "chutes_fora", "alvo_casa", "alvo_fora",
            "deep_casa", "deep_fora", "ppda_casa", "ppda_fora",
            "us_prob_casa", "us_prob_empate", "us_prob_fora",
        ]])

        # ---------- chutes ----------
        sh = ler_csv(pasta / "shot_data.csv")
        for c in ["X", "Y", "xG"]:
            sh[c] = corrigir_mil(sh[c], 1)
        sh["liga"] = liga
        chutes.append(sh)

        # ---------- jogadores (temporada) ----------
        pl = ler_csv(pasta / "player.csv")
        pl["liga"] = liga
        # Quem trocou de time no meio da temporada aparece como "Time A,Time B".
        # Mantemos a linha em cada um dos times (os numeros sao do total da temporada).
        pl["team_title"] = pl["team_title"].str.split(",")
        pl = pl.explode("team_title")
        # Atencao: no Understat a coluna "time" e minutos jogados (em ingles).
        jogadores.append(pl.rename(columns={
            "year": "temporada", "time": "minutos", "team_title": "time",
        }))

    partidas = pd.concat(partidas, ignore_index=True).sort_values("data")
    chutes = pd.concat(chutes, ignore_index=True)
    jogadores = pd.concat(jogadores, ignore_index=True)

    # Checagem rapida: o xG da partida deve ser parecido com a soma dos chutes.
    soma = chutes.groupby(["match_id", "h_a"]).xG.sum().unstack()
    chk = partidas.join(soma, on="id")
    ok = ((chk.xg_casa - chk.h).abs() < 0.05).mean()
    print(f"Partidas: {len(partidas):,} | Chutes: {len(chutes):,} | Jogadores: {len(jogadores):,}")
    print(f"xG da partida ~ soma dos chutes em {ok:.1%} dos jogos")
    print(partidas.groupby(["liga", "temporada"]).size().unstack().to_string())

    partidas.to_csv(destino / "partidas.csv", index=False)
    chutes.to_csv(destino / "chutes.csv", index=False)
    jogadores.to_csv(destino / "jogadores.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
