# Ideias para o zeit

Ideias de evolução da API, divididas em fases. Cada fase termina com testes passando,
versão nova (minor) e commit. Uma fase concluída é marcada como **Feito** (versão).

## Objetivo: carregar, rodar, exportar

Hoje um fluxo simples (ler um stack anual de NDVI, rodar o LandTrendr e exportar a maior
perda) pede rasterio, montar `years` à mão, carregar `crs`/`transform` até o fim e saber
qual das várias funções de LandTrendr usar (`run_landtrendr`, `run_landtrendr_batch`,
`run_landtrendr_array`, `run_landtrendr_image`, `DataArray.zeit.run_landtrendr`). A meta
é que a georreferência **e o tempo** viajem junto com o dado, como no landschaft, e que
cada algoritmo seja uma função só, que entende o formato da entrada:

```python
import zeit

ndvi = zeit.load_raster("LT_Stack_NDVI_Rondonia.tif")    # (time, y, x), anos lidos de "yr1985"...
lt = zeit.landtrendr(ndvi)                                # Dataset georreferenciado
events = zeit.extract_events(lt, event_type="loss")
zeit.save_raster(events, "lt_rondonia")                   # um GeoTIFF por métrica
```

## Convenção do cubo

Todo o zeit troca dados no mesmo formato:

- `xarray.DataArray` com dims `(time, y, x)` (um índice) ou `(time, band, y, x)` (várias
  bandas espectrais, ex.: entrada do CCDC); `(y, x)` para um mapa só.
- `time` é uma coordenada `datetime64`. Cada algoritmo converte para o que precisa
  (anos inteiros no LandTrendr, dias ordinais no CCDC, ano fracionário no BFAST).
- Georreferência via `.rio` (CRS, transform, nodata), com coordenadas `x`/`y`.
- O dtype original é mantido (`masked="auto"`): um NDVI Int16 escalado por 10000
  continua Int16; floats têm o nodata como NaN.
- Quando o tempo não pode ser inferido, a dimensão das bandas se chama `band` e os
  algoritmos pedem `years=`/`dates=` com uma mensagem clara.

## Fase 1: `load_raster` — **Feito** (0.27.0)

`zeit.load_raster(source, *, dates=None, start_year=None, band=None, chunks=None,
clip=None, masked="auto", pattern=None, date_format=None, validate=None)` devolve um
cubo georreferenciado. Substitui o `zeit.io.load_raster` atual, que devolve
`(numpy, profile)` (quebra de compatibilidade aceita: zeit ainda é 0.x).

Entradas:

| Entrada | Exemplo | De onde vem o tempo |
|---|---|---|
| GeoTIFF (ou qualquer raster GDAL) multibanda, uma banda por data | stacks do GEE/LT-GEE | `dates=`/`start_year=`, depois a metadata gravada pelo `save_raster` (`ZEIT_TIME`), depois descrição das bandas (`yr1985`, `1985`, `2020-01-15`, `20200115`, `2020_01_15`), depois o `_dates.csv` antigo |
| Pasta, glob ou lista de rasters de uma data cada | ARD local | data no nome do arquivo (padrões comuns, ou `pattern=` com grupos `date`/`band` como no `build_local_cube`) |
| Descrições `data_banda` (`2020-01-15_red`) | export 4D do `save_raster` | vira `(time, band, y, x)` |
| Zarr (`.zarr`) e NetCDF (`.nc`) | `to_zarr_optimized` | coordenada `time` gravada |
| `DataArray`/`Dataset` em memória | `build_time_series`, composites | normaliza dims, georreferência e tempo |
| numpy + `dates`/`start_year` (+ `like=` para georreferenciar) | dados já lidos | dos argumentos |

- `chunks=None` carrega em memória; `chunks="auto"` (ou dict) devolve um cubo dask lazy.
- `clip=` lê só a janela de uma região (bounds ou geometrias).
- `validate="landtrendr"|"ccdc"` mantém os avisos de escala/tamanho do `raster_check`.
- `build_local_cube` passa a ser um atalho para `load_raster(pasta, pattern=...)`.
- Os algoritmos chamam o próprio `load_raster` para aceitar qualquer uma dessas entradas
  (para `DataArray`/`Dataset` em memória ele só normaliza, sem copiar nem carregar).
- Implementado em `zeit/_load.py` (leitura) e `zeit/_time.py` (datas: rótulos, nomes de
  arquivo e conversões para anos, dias ordinais e ano fracionário).
- `load_raster` e `save_raster` exportados no `zeit` (hoje só em `zeit.io`).

## Fase 2: `save_raster` simétrico — **Feito** (0.28.0)

`zeit.save_raster(data, path, *, like=None, crs=None, transform=None, nodata=None,
dtype=None, band_names=None, compress="deflate", driver=None)` devolve o `Path` gravado.

- Aceita `DataArray`, numpy/dask (georreferenciado por `like=`, um raster ou caminho),
  `xr.Dataset` e `dict` de mapas (ex.: o resultado de `extract_events`).
- `Dataset`/`dict`: caminho sem extensão vira pasta com um GeoTIFF por variável;
  caminho `.tif` vira um multibanda com os nomes nas descrições das bandas.
- `time` vai para as descrições das bandas (ISO, `1985-01-01`) e para a metadata
  (`ZEIT_TIME`), para o `load_raster` ler de volta sem arquivo extra. O `_dates.csv`
  deixa de ser escrito por padrão.
- `(time, band, y, x)` vira bandas `data_banda`.
- NaN → nodata em floats; `bool` → `uint8`; inteiros de 64 bits reduzidos ao menor tipo
  que cabe; tiled + predictor; BigTIFF quando precisar; dask escrito bloco a bloco.
- Formato pela extensão (`.tif`, `.nc`, `.zarr`, ...) ou `driver` (`"COG"`).
- Sem `print`; sem georreferência, um aviso em vez de uma matriz identidade silenciosa.
- `reference_cube=` continua aceito como nome antigo de `like=` (DeprecationWarning).
- Implementado em `zeit/_save.py`. O `get_georef` passou a pôr a origem no canto da
  célula (as coordenadas `x`/`y` são centros; antes ficava meio pixel deslocada).

## Fase 3: `zeit.landtrendr` — **Feito** (0.29.0)

Uma função só: `zeit.landtrendr(data, *, years=None, direction="loss", max_segments=6,
... , band=None, chunks=None, n_jobs=-1)`.

- Entende a entrada: série de um pixel (lista/numpy 1D/`Series`), numpy 3D + `years`,
  cubo `DataArray` (em memória ou dask), caminho de arquivo (lido em blocos), `Dataset`
  ou cubo 4D com `band=`.
- Anos tirados de `time` quando houver; `years=` só para numpy ou cubos sem tempo.
- `direction="loss"|"gain"` substitui o `modifier` (±1) e fica gravado no resultado.
- Resultado: `xr.Dataset` georreferenciado com `vertex_year`/`vertex_value`
  `(vertex, y, x)`, `n_vertices` e `rmse` `(y, x)`; `fitted=True` acrescenta a série
  ajustada `(time, y, x)`.
- `zeit.extract_events` aceita esse `Dataset` (usa o `rmse` para o DSNR e a `direction`
  como `event_type` padrão) e devolve um `Dataset` georreferenciado; numpy continua
  aceito.
- O módulo `zeit/landtrendr.py` vira `zeit/_landtrendr.py` (o nome `zeit.landtrendr`
  passa a ser a função). `run_landtrendr`, `run_landtrendr_batch` e
  `run_landtrendr_array` ficam como blocos internos; `run_landtrendr_image` e o
  accessor `run_landtrendr` são substituídos (`DataArray.zeit.landtrendr()` delega para a
  função nova). CLI, exemplos e docs passam a usar `zeit.landtrendr`.
- `nodata="auto"`: o NoData do raster; em dados inteiros sem NoData, `0` (como o Earth
  Engine exporta pixels mascarados; o stack de Rondônia tem 10 mil pixels com anos
  zerados que virariam perdas falsas). `nodata=None` usa só NaN.
- `extract_events` deixou de contar um segmento plano (magnitude 0) como evento, e o
  numba passou a compilar uma vez por processo (antes, a cada chamada).
- `save_raster` de um Dataset/dict grava todas as variáveis juntas, faixa a faixa: com
  um resultado lazy, o LandTrendr roda uma vez só para todos os mapas.
- Implementado em `zeit/_lt.py`; o resultado é idêntico ao do `run_landtrendr_array`
  (testado pixel a pixel no stack de Rondônia).

## Fase 4: `zeit.ccdc` — **Feito** (0.30.0)

Mesmo padrão para o CCDC/COLD: `zeit.ccdc(data, *, qa=None, dates=None, bands=None, ...)`
aceita o cubo `(time, band, y, x)` (em memória ou dask), um raster com bandas
`data_banda`, um raster intercalado por data com `dates`/`bands`, numpy com `dates` ou um
pixel (`DataFrame` indexado por data, ou `DataArray (time, band)`), e tira as datas
ordinais de `time`.

- `qa` pode ser o nome de uma banda do cubo (sai das bandas espectrais), um cubo
  `(time, y, x)` ou `None`; `detection_bands`, `tmask_bands` e `thermal_band` aceitam
  nomes de banda.
- Resultado: `Dataset` com `t_start`/`t_end`/`t_break` (datas, `NaT` além do último
  segmento), `n_segments`, `rmse (segment, band)` e `coefs (segment, band, coef)`.
- `predict_synthetic_image(segments, "2020-07-01")` devolve a imagem `(band, y, x)`
  georreferenciada (também lazy); a chamada numpy antiga continua aceita.
- `save_raster` grava datas como ano decimal e achata dimensões extras em bandas
  nomeadas (`1_blue_a0`); `load_raster` mantém a ordem das bandas de um stack
  `data_banda` (antes o `unstack` ordenava alfabeticamente).
- `run_ccdc_array`/`run_ccdc_image`/accessor `run_ccdc` saíram da API pública; o módulo
  `zeit/ccdc.py` virou `zeit/_ccdc.py`. A CLI `zeit ccdc` lê as datas dos nomes das
  bandas ou de `--dates-file` (o fallback de datas fictícias de 16 dias saiu).
- Implementado em `zeit/_ccdc_api.py`; idêntico ao motor de um pixel, segmento a segmento.

## Fase 5: BFAST, Mann-Kendall e fenologia — **Feito** (0.31.0)

`zeit.bfast_monitor(data, monitor_start)`, `zeit.bfast_lite`, `zeit.bfast`,
`zeit.mann_kendall` e `zeit.phenology` no mesmo padrão: qualquer entrada, tempo tirado do
cubo e saída `Dataset` georreferenciado com uma variável por métrica.

- `start_time` e `frequency` (o eixo `ts` do R) saem das datas: a frequência do
  espaçamento mediano (23 para 16 dias, 12 mensal, 1 anual) e o início da primeira data;
  dados os dois, a série não precisa de datas. `monitor_start` aceita data ou ano decimal.
- Fenologia: `curve="beck"`, `method="threshold"` por nome; a numeração de dias e o
  `base_year` saem das datas (antes o usuário montava `dates_doy` à mão);
  `max_seasons` padrão = número de anos. Corrigido: com `annual=True`, o LOS (uma
  duração) era decodificado como data e caía sempre no primeiro ano; agora vai para o ano
  do POP, como R2/RMSE.
- `nodata="auto"` como no LandTrendr e no CCDC.
- No `bfast`, a métrica `time` virou `break_time` (colidia com a coordenada `time`).
- `run_*_image` e os métodos `run_*` do accessor saíram; `zeit/bfast.py` e
  `zeit/phenology.py` viraram `_bfast.py` e `_phenology.py`; o `raster.py` ficou só com
  os motores numpy do LandTrendr e do CCDC. A CLI grava o mesmo `<prefix>.tif`, com
  `--start-time`/`--frequency` opcionais.
- `save_raster` nomeia as bandas pela coordenada da dimensão (anos, vértices...).
- Implementado em `zeit/_series_api.py`; resultados idênticos aos motores.

## Fase 6: arrumação final — **Feito** (0.32.0)

- `import zeit` de ~19 s para ~2 s: `zeit.ai` (torch + transformers), os construtores de
  cubo STAC (pystac-client, stackstac) e o classificador CCDC (sklearn) carregam no
  primeiro uso, pelo `__getattr__` do módulo (`tests/test_package.py` garante que o
  torch e o stackstac não voltem ao import).
- Página "Upgrading to the one-function API" (`docs/getting-started/migrating.md`) com a
  tabela do que saiu e do que substitui, e quickstart carregar, rodar, exportar no README.
- README, quickstart, conceitos, tutoriais, exemplos e CLI já foram migrados em cada fase;
  `sync_api --check` e `mkdocs build --strict` limpos.

## Fase 7: `zeit.plot` — **Feito** (0.33.0–0.37.0)

Uma função para ver qualquer coisa do zeit: o cubo carregado, um resultado (`Dataset` do
LandTrendr, CCDC, BFAST...), um mapa ou a série de um pixel. O foco são rasters, e
principalmente séries temporais densas e grandes (centenas de datas, milhares de pixels de
lado), que precisam rodar fluidas. Vetores entram como sobreposição.

```python
zeit.plot(ndvi)                          # cubo (time, y, x): slider no tempo, legenda contínua
zeit.plot(loss.yod)                      # mapa de anos: paleta sequencial com anos na legenda
zeit.plot(classes, basemap="satellite")  # categórico, sobre imagem de satélite
zeit.plot(ndvi, window=True)             # janela separada, fora do Jupyter
zeit.plot(ndvi, vector="talhoes.gpkg")   # contornos por cima
```

### O que ela precisa fazer

- **Entender o dado** (a mesma ideia do resto da API): `DataArray`/`Dataset`, numpy,
  caminho de arquivo (via `load_raster(chunks="auto")`), resultado de algoritmo. Um `time`
  vira slider; um `band` com 3 bandas nomeadas (red/green/blue) vira RGB; um `Dataset` vira
  um seletor de variáveis.
- **Escolher as cores sozinha:**
  - inteiros com poucos valores, `bool` ou classes → categórico, cor por valor e legenda
    com os rótulos (do colormap embutido no GeoTIFF, quando houver);
  - floats → contínuo, limites robustos (percentis 2–98, calculados numa amostra e não
    no cubo inteiro);
  - valores em torno de 0 (slope, magnitude, diferença) → divergente centrado em 0;
  - datas e anos (`yod`, `t_break`) → sequencial com anos na legenda;
  - NaN/NoData transparentes. Tudo sobrescrevível (`cmap=`, `vmin=`, `vmax=`, `kind=`).
- **Slider rápido** no tempo, com play/pause e passo ajustável; datas no título.
- **Legenda/colorbar** sempre, e inspeção de valor ao passar o mouse.
- **Basemap opcional** com imagem de satélite (Esri World Imagery) ou mapa (OSM/Carto),
  reprojetado para o CRS do raster, com transparência ajustável na camada de cima.
- **Clicar num pixel e ver a série dele** num painel ligado, com o ajuste do algoritmo
  quando houver (vértices do LandTrendr, modelo do CCDC, quebras do BFAST). É o uso mais
  comum na hora de calibrar parâmetros.
- **Jupyter e fora dele:** widget no notebook, janela própria em script (`window=True`,
  padrão fora do Jupyter), e figura estática (PNG/PDF) para relatórios.

### Tecnologias avaliadas

| Ferramenta | Pontos fortes | Limites para o zeit |
| :--- | :--- | :--- |
| **fastplotlib** (pygfx/WGPU) | Renderiza na GPU (Vulkan/DX12/Metal); `ImageWidget` com sliders de tempo para pilhas de imagens, aceita arrays "array-like"; roda no Jupyter (jupyter_rfb) e em janela Qt/glfw com o mesmo código | Sem noção de mapa (CRS, basemap); desempenho com arrays lazy (dask/zarr) no slider precisa ser medido; ainda em versão 0.x |
| **napari** | Visualizador n-D maduro; usa dask/zarr para carregar só o que aparece na tela; já usado com centenas de cenas Sentinel; pirâmides multiescala | Janela Qt (no notebook é limitado); dependência pesada; sem basemap |
| **HoloViz** (hvplot + datashader + Panel/GeoViews) | Basemaps prontos, CRS, `panel serve`/navegador fora do Jupyter; datashader agrega rasters enormes | Cada passo do slider faz ida e volta ao servidor e re-sombreamento (relatos de ~7 s por raster grande): lento para séries densas |
| **lonboard** (deck.gl) | GPU no navegador, excelente para vetores grandes | Focado em vetores; raster só como bitmap; só Jupyter |
| **leafmap / localtileserver** | Basemaps e COGs em mapa web | Um servidor de tiles por imagem; lento para passar por muitas datas |
| **matplotlib** | Universal, figuras estáticas de publicação | CPU; lento para animar séries grandes |

### Resultados do 7a (prova de conceito, RTX 3060, Edge, JupyterLab local)

Protótipo e scripts em `scratch/plot7a/` (fora do git). Três caminhos comparados:
**A** fastplotlib (renderiza na GPU do kernel e manda JPEG por quadro), **B** widget
próprio (anywidget + WebGL2: o quadro vai cru em `uint8` e a paleta é aplicada na GPU do
navegador) e **C** matplotlib (o que o ipympl faz).

| Medida | A. fastplotlib | B. anywidget + WebGL2 | C. matplotlib |
| :--- | :--- | :--- | :--- |
| Custo no servidor por quadro | 8–9 ms (render + JPEG) | 1,5–1,8 ms (quantizar) | 106–133 ms |
| Bytes por quadro | 70–230 KB (JPEG q80) | 300–450 KB cru (190–290 KB com zlib) | 265–490 KB (PNG) |
| Quadros/s no slider, notebook local | 60 (limite padrão do rendercanvas) | **144** (o teto do navegador) com quadros pré-carregados; ~200/s pedindo ao kernel | ~8 (limite do servidor) |
| Desenho no navegador | — | 0,1 ms por quadro | — |
| Pré-carga Rondônia (40 × 557×562) | — | 12,5 MB em 0,18 s | — |
| Pré-carga cubo denso (240 × 682×682) | — | 112 MB em 1,4 s | — |

Leitura dos dados (bomba de quadros): 0,1–7 ms por data na resolução da tela (TIF e Zarr);
o único custo alto é a primeira leitura de um TIF intercalado por pixel (~0,75 s para o
cubo inteiro, uma vez). Não é o gargalo.

A emulação de rede do Chrome não limita websockets de forma realista, então o caso de
notebook remoto (JupyterHub, Colab) ficou como estimativa: A precisa de uma ida e volta ao
kernel por quadro, com no máximo 2 quadros em trânsito (fps ≤ 2/latência: 100 ms →
~20 fps) e ~6–14 MB/s para 60 fps; B paga a pré-carga uma vez (12,5 MB: ~5 s a 20 Mbps,
~1 s a 100 Mbps) e depois não usa mais a rede.

### Decisão: caminho B como motor do `zeit.plot`

- **Depois de carregado, o slider não depende do kernel nem da rede:** roda no limite do
  navegador, e continua funcionando enquanto o kernel executa outra célula (com A, o
  viewer congela durante qualquer célula, porque cada quadro é renderizado em Python).
- **Não exige GPU no servidor:** quem desenha é a GPU do notebook do usuário, via WebGL.
  Kernels em JupyterHub/servidores raramente têm GPU; o fastplotlib precisa dela (ou cai
  em renderização por software) na máquina do kernel.
- **Dado exato, sem JPEG:** mapas categóricos ficam nítidos, e a cor e o valor sob o mouse
  vêm do próprio dado.
- **Uma implementação para todo lugar:** anywidget roda em JupyterLab, Notebook 7, VS Code
  e Colab; fora do notebook, o mesmo HTML/JS abre numa janela (pywebview) ou aba do
  navegador servida localmente. Leve: anywidget é a única dependência nova obrigatória.
- **Basemap direto no navegador:** os tiles XYZ (Esri World Imagery, OSM) são baixados
  pelo próprio navegador, como num Leaflet; com basemap, os quadros vão reprojetados para
  Web Mercator na resolução da tela (barato no servidor).
- **Custos e mitigação:** memória do navegador e pré-carga em conexões lentas. Pré-carregar
  progressivamente (o primeiro quadro na hora, os demais em segundo plano, primeiro em
  resolução reduzida), comprimir os quadros, e para cubos grandes manter no navegador
  uma janela de datas em torno do slider (LRU), pedindo o resto ao kernel (~5 ms por
  quadro, medido).
- **Precisão:** `uint8` dá 254 níveis para a cor (suficiente para ver); o valor exato sob o
  mouse vem do kernel sob demanda, ou os quadros vão em `uint16` quando pedido.
- fastplotlib fica de fora do núcleo; pode voltar como backend opcional de janela nativa
  se a medição da janela pywebview não for boa.
- matplotlib continua para figuras estáticas (`static=True`, PNG/PDF).

### Próximos passos (7b em diante)

1. 7b: estático com matplotlib + a inferência de cores e legendas (compartilhada com o
   viewer interativo). **Feito** (0.33.0): `zeit/_plot/` (`_data.Frames` vê qualquer
   entrada como quadros 2-D, toda dimensão além de `y`/`x` vira eixo de quadros com
   rótulos como os do `save_raster`; `_style.infer_style` escolhe contínuo, divergente,
   categórico, anos ou RGB a partir de uma amostra; `_static` desenha mapa, grade de datas
   ou série). `load_raster` passou a nomear o cubo pelo arquivo (a paleta de vegetação vem
   do NDVI/NBR no nome) e fecha os arquivos lazy na saída do Python.
2. 7c: viewer interativo (o protótipo B evoluído): pan/zoom, colorbar, valor sob o mouse,
   play/pause, pré-carga progressiva, seletor de variável para Datasets, RGB. **Feito**
   (0.34.0): `_session.Session` responde aos pedidos do navegador (`meta`, `frames`,
   `detail`, `select`) sem saber o transporte; `_widget` leva os pedidos pelas mensagens do
   anywidget; `viewer.js` (WebGL2, texturas inteiras + LUT) pré-carrega a partir do quadro
   atual para os dois lados (2 pedidos em voo, LRU de 400 MB, quadros comprimidos com
   deflate), busca o recorte em resolução maior ao dar zoom com o viewer parado, e mostra
   colorbar ou legenda, valor e coordenadas sob o mouse, play com fps ajustável e teclado
   (espaço, setas). `zeit.plot` abre o viewer no notebook e a figura fora dele.
3. 7d: clicar num pixel e ver a série com o ajuste do algoritmo. **Feito** (0.35.0):
   `zeit.plot(cube, fit=resultado)`; `_fit.overlays` traduz cada resultado em linhas,
   marcas e faixas (vértices do LandTrendr, modelos harmônicos e quebras do CCDC, evento do
   `extract_events`, quebras do BFAST, reta de Theil-Sen do Mann-Kendall), casando o
   resultado com o dado pelas coordenadas. No viewer, o clique marca o pixel e desenha o
   gráfico SVG com a data atual e clique no gráfico para pular de data; em estático,
   `zeit.plot(cube, fit=lt, pixel=(x, y), static=True)`.
4. 7e: basemap e vetores; avaliar MapLibre GL (camada WebGL própria sobre o mapa) contra
   pan/zoom e tiles feitos à mão. **Feito** (0.36.0), à mão (sem JS externo, funciona
   offline sem o basemap): o navegador baixa os tiles XYZ e os posiciona interpolando em
   duas grades de controle célula ↔ lon/lat calculadas no Python (qualquer CRS, sem
   reprojetar os quadros); `basemap="satellite"|"osm"|"light"|"dark"|"topo"`, nome do
   xyzservices ou URL; `vector=` (arquivo, GeoDataFrame, shapely) desenhado por cima com
   halo; slider de opacidade e atribuição. Estático: tiles baixados (cache em
   `~/.cache/zeit/tiles`), mosaico reprojetado para o CRS dos dados. Os tiles da CartoDB
   passaram a exigir chave: `light`/`dark` usam os fundos cinza da Esri.
5. 7f: janela fora do notebook (pywebview ou navegador), testes (Playwright com Edge/Chromium
   em modo headless, como no 7a) e docs. **Feito** (0.37.0): `_window.show_window` serve o
   mesmo viewer num servidor HTTP em 127.0.0.1 com token aleatório (pywebview num processo
   filho quando instalado, senão o navegador); num script bloqueia até a janela fechar,
   como `plt.show()`. `zeit.plot` escolhe sozinho: widget no notebook, janela num script ou
   terminal, figura com `save=` ou sem tela (CI, testes, servidor sem display,
   `ZEIT_PLOT=static`). Teste de ponta a ponta no Edge headless. Medido no cubo denso
   (240 × 2048², Zarr lazy): primeiro quadro em ~1 s, as 240 datas em 8,5 s, play a 60 fps
   exatos. A leitura dask fica em uma computação por vez (computações simultâneas se
   atrapalham: pré-carregar lotes em threads piorou de 9 para 15 s); a codificação e a
   compressão dos quadros rodam em paralelo. Docs: `docs/api/plot.md` e o tutorial
   `docs/tutorials/plotting.md`.

### Dependências

`anywidget` (obrigatória para o interativo, leve) e `matplotlib` (estático); `pywebview`
opcional para a janela nativa; `xyzservices` para nomear os basemaps. Tudo no extra
`pip install zeit-cdts[plot]`, sem pesar no `import zeit`.

## Fase 8: grade de referência, FTV e resultados que se salvam — **Feito** (0.38.0–0.40.0)

Os três itens que estavam em "Para depois". Vêm antes da Fase 9 porque o `like=` é o que
destrava combinar fontes (Landsat com Sentinel, um cubo com uma máscara de outra grade, cenas
de órbitas diferentes numa pasta).

### 8a: `load_raster(..., like=)` com o warp do landschaft em C++ — **Feito** (0.38.0)

`zeit.load_raster(source, *, like=None, resampling="auto", ...)` devolve o cubo **na grade
de `like`**: o mesmo CRS, transform, tamanho e as mesmas coordenadas `x`/`y` (bit a bit,
para o xarray alinhar sem reindexar). `time` e `band` não mudam. Uma função só também para
o que já está carregado: `zeit.load_raster(cube, like=ref)` faz o papel do `match_grid`.

- `like`: `DataArray`/`Dataset` ou caminho de raster; só a grade é lida (nada de dados).
  Com numpy continua como hoje (georreferencia, tamanho igual obrigatório): nos dois casos
  o resultado está na grade de `like`.
- `resampling="auto"`: nearest para inteiros e `bool` (classes, QA, índices escalados
  Int16: o valor é um que foi observado, e bits de QA nunca se misturam), bilinear para
  floats; bandas de QA pelo nome (`qa`, `fmask`, `scl`, `pixel_qa`...) sempre nearest. Ou
  um método do GDAL (`"nearest"`, `"bilinear"`, `"cubic"`, `"average"`, `"mode"`...).
- **Máscara por data, não a unificada do GDAL.** O kernel do landschaft segue o GDAL:
  uma célula é válida se *alguma* banda não for NoData. Numa série temporal cada data tem
  as próprias nuvens, então uma célula NaN numa data e válida nas outras entraria no
  bilinear/average dessa data e espalharia o NaN (o `average` de uma célula grossa com um
  pixel nublado daria NaN em vez da média dos limpos). Aqui cada plano `(time, band)` tem
  a própria máscara; o resultado de cada data é o do GDAL warpando aquela data sozinha
  (é com isso que os testes comparam).
- **Coordenadas uma vez só:** a grade de coordenadas de origem (nós exatos a cada 16
  células, refinados onde a interpolação erra mais que a tolerância) é calculada uma vez
  por par de grades e serve para todas as datas e bandas. Numa série de 240 datas o custo
  da transformação (PROJ) é pago uma vez, não 240.
- **Sem warp quando não precisa:** mesma grade → nada; mesmo CRS, mesma resolução e
  deslocamento inteiro de células → recorte/preenchimento por índices (o caso comum de
  "cortar na extensão da referência").
- **Lazy e por janela:** com `chunks=`, o resultado é dask em blocos fixos ancorados na
  origem de `like`, cada um lendo só a janela de origem que vê (mais o raio do filtro);
  `time` mantém os chunks. De um arquivo grande, só a região de `like` é lida. Em memória,
  lazy, de arquivo e com qualquer número de threads, os mesmos bits.
- **Pasta de cenas com grades diferentes:** `load_raster("cenas/", like="ref.tif")`
  warpa cada arquivo para a grade de `like` antes de empilhar (hoje um arquivo fora da
  grade do primeiro dá erro, `_load.py`).
- `clip=` junto com `like=`: o recorte é aplicado na grade de `like`.

Implementação: o kernel do landschaft 1.35.0 (o porte do `gdalwarpkernel.cpp` do GDAL
3.12, validado bit a bit contra o GDAL no landschaft) em `src/warp.cpp`/`.hpp`, com os
bindings em `src/warp_python.cpp` (`_core.warp.warp`, `coords`, `lattice_checks`); a parte
de rasters do `_reproject.py` (grade de coordenadas, escala dos kernels, tarefas lazy) em
`zeit/_warp.py`, e o transformador do GDAL do rasterio por ctypes (pyproj de reserva) em
`zeit/_gdaltransform.py`. Vetores e o método `sum` (que no landschaft roda o próprio GDAL)
ficaram de fora. Mudanças em relação ao landschaft:

- `WarpSpec::per_band`: cada banda com a própria fonte e destino de uma banda só (máscara e
  AvoidNoData próprios), usando a mesma linha de coordenadas; o zeit sempre usa.
- O número de threads vai em cada chamada (`n_threads`), e o OpenMP da thread que chama
  volta ao que era depois: o `omp_set_num_threads` não pode mudar o padrão
  (`omp_get_max_threads() - 1`) dos outros motores.
- Tarefas lazy divididas também nos grupos de datas (os chunks do cubo), não só em linhas e
  colunas: um cubo de 240 datas não vira uma tarefa de 240 × 1024².
- O recorte por índices (mesmo CRS e células, deslocamento inteiro) não passa pelo kernel;
  o resultado é o do GDAL, que também toma o nearest numa translação de células inteiras.
- QA pelo nome sempre nearest, separado das outras bandas e reordenado no fim.

Licença: o código é do mesmo autor e entra no zeit como GPL-2.0-or-later; o GDAL (MIT)
está no `THIRD_PARTY_NOTICES.md`.

Testes (`tests/test_warp.py`, 74): cada data igual ao GDAL warpando aquela data sozinha
(`tolerance=0`, os 13 métodos; uint8/uint16/int16/int32/float64, com e sem NoData; NaN em
lugares diferentes por data); um `average` cuja célula grossa tem um pixel nublado numa
data só; a tolerância padrão perto da exata; sem a DLL do GDAL (pyproj); memória = lazy =
arquivo = qualquer número de threads; o recorte igual ao GDAL; `load_raster` com `like=`
DataArray/caminho, `clip=`, `masked=`, pasta com uma cena em EPSG:4326 entre cenas em UTM;
bandas de QA.

Medido (cubo de 240 × 1000 × 1000 float32 com nuvens por data, UTM 33N → EPSG:3035,
i5-13600K, 19 threads), contra o `rioxarray.reproject_match`: nearest 0,46 s contra 2,4 s,
bilinear 0,70 s contra 22,6 s, average 0,90 s contra 6,4 s. O rioxarray deixa NaN a mais
em 0,13% das células no bilinear (as bordas das nuvens, pela máscara unificada).

### 8b: `zeit.landtrendr(..., ftv=[...])` — **Feito** (0.39.0)

Fitted-to-vertices como no LT-GEE: segmenta uma banda (`band=`) e ajusta as outras com os
mesmos anos de vértice. `ftv=["nbr", "tcw"]` (nomes de banda do cubo `(time, band, y, x)`
ou variáveis do `Dataset`) acrescenta ao resultado `ftv_<banda>` `(time, y, x)` com a série
ajustada e `vertex_value_<banda>` `(vertex, y, x)` com o valor ajustado em cada ano de
vértice.

- Porte do `apply_fitted_trajectory_v1.pro` + `ftv_v1.pro` (LLR-LandTrendr) em
  `src/landtrendr.cpp` (`fit_to_vertices`, `fit_to_vertices_batch`), reaproveitando o
  `desawtooth`, o `find_best_trace` (`fit_piecewise_sequential`) e o `fill_from_vertices`
  (`interpolate_fit`) do motor. A banda é desawtoothed com `spike_threshold` e não é
  invertida pelo `direction` (o original deixa o `modifier` comentado).
- Um ano de vértice sem observação na banda (nuvem só nela) vai para a última observação
  antes dele, ou para a primeira depois quando aquela já é vértice; primeiro/último anos
  ausentes ganham vértices planos, e o de menor ângulo sai se passar da contagem, como no
  `ftv_v1`.
- As bandas entram empilhadas com a segmentada no mesmo bloco: lazy, o LandTrendr e os
  FTV rodam juntos, uma vez por bloco.
- Paridade (`tests/test_landtrendr_ftv.py`): 10 casos rodados no IDL original sob o GDL
  (com o `regress.pro` sobre `LINFIT` do harness da paridade do LandTrendr): vértices
  observados, desawtooth, vértice nublado para trás e para frente, pontas ausentes, dois
  vértices, duas perturbações. Valores dos vértices iguais na precisão do float32 do
  original e a série truncada (o original guarda o `yfit` num array inteiro) igual em
  todos os anos.
- O `apply_vertices` (que só interpola os valores brutos) ficou, com a documentação
  apontando para o `ftv=`.

### 8c: resultados com `.save()` e `.plot()` — **Feito** (0.40.0)

`.zeit.save(caminho, **kwargs)` e `.zeit.plot(**kwargs)` em qualquer `DataArray` e, por um
accessor novo (`ZeitDatasetAccessor`), em qualquer `Dataset`, delegando para
`save_raster` e `zeit.plot`, como os `Saveable` do landschaft:
`zeit.landtrendr(ndvi).zeit.save("lt")`, `lt.zeit.plot()`, `loss.yod.zeit.plot()`. O
`sync_api` nomeia os métodos do accessor de Dataset como `Dataset.zeit.<método>`.

## Fase 9: o resto da API no padrão do cubo — **Feito** (0.41.0–0.42.0)

As Fases 3–5 levaram os algoritmos de mudança para "uma função, qualquer entrada, saída
georreferenciada". O que sobrou ainda recebe numpy cru, datas montadas à mão ou caminhos de
entrada e saída:

| Hoje | Depois |
| :--- | :--- |
| `run_twdtw`, `run_twdtw_batch`, `classify_twdtw(values, dates, patterns)` (fora do `__all__`) | `zeit.twdtw(cube, patterns)`: padrões como `dict` nome → série (`DataFrame`/`DataArray` com datas) ou amostras de pixels; saída `Dataset` com `label`, `distance` e a distância por padrão |
| `run_tmask_pixel`, `apply_tmask_stack(dates, green, swir)` | `zeit.tmask(cube)`: bandas `green`/`swir1` pelo nome no cubo `(time, band, y, x)`, datas de `time`; saída máscara `(time, y, x)` `bool` |
| `apply_savgol_filter`, `apply_whittaker_filter` (numpy, Whittaker fora do `__all__`) | `zeit.smooth(cube, method="whittaker"\|"savgol", ...)`: mantém `time`, georreferência e dtype; Whittaker com pesos pelo espaçamento das datas e NaN como peso 0 |
| `run_snic`, `snic_grid`, `snic_to_polygons` | `zeit.snic(cube, spacing=...)`: `Dataset` com `segment (y, x)` e médias; `.to_polygons()` já com CRS e transform |
| `train_ccdc_classifier`, `classify_ccdc_stack(clf, path, path)` | `zeit.classify(result_ou_cubo, model)`: aceita o `Dataset` do `zeit.ccdc` (coeficientes numa data, via `predict_synthetic_image`) ou qualquer cubo; treino a partir de pontos (`GeoDataFrame` com a coluna da classe) |
| `apply_mmu_filter(path, path)`, `apply_majority_filter`, `apply_bayesian_filter` (numpy) | mesmos nomes recebendo e devolvendo `DataArray` |
| `extract_water_mask(coefs, idx, idx)` | bandas pelo nome a partir do resultado do `zeit.ccdc` |
| `regularize_time_series(cube, freq)` | `load_raster(..., freq="16D")` ou `zeit.regularize(cube)` com o tempo do cubo; decidir na hora |

- Mesmo roteiro das fases anteriores: entrada lida pelo `load_raster`, motor antigo vira
  bloco interno, resultado idêntico ao motor, CLI/docs/exemplos migrados na mesma fase,
  linha nova na página "Upgrading to the one-function API".
- `zeit.plot(cube, fit=...)` passa a desenhar também o TWDTW (padrão alinhado) e a curva
  suavizada.
- Dividida em 9a (TWDTW e suavização, que são as que mais aparecem nos tutoriais) e 9b
  (TMASK, SNIC, classificação, filtros, máscara de água e regularização).

### 9a: `zeit.twdtw` e `zeit.smooth` — **Feito** (0.41.0)

- `zeit.twdtw(data, patterns, *, band, steepness=0.1, midpoint=50, cycle="year",
  max_elapsed, nodata, chunks, n_jobs)`: a distância do pacote R twdtw 1.0.1 (Maus), não
  mais a parametrização própria (`alpha`, `beta`, `gamma`): peso logístico
  `1 / (1 + exp(-steepness (Δt - midpoint)))`, Δt entre dias do ano dando a volta no ano
  (`cycle_length` novo no `TWDTWParams`, 0 mantém o antigo), o padrão casando em qualquer
  trecho da série (`subsequence_matching`), datas sem valor fora da série de cada pixel
  (o lote do C++ passou a descartar NaN, como o `complete.cases` do R; antes uma nuvem
  estragava a distância do pixel). Paridade com o R (`tests/test_twdtw_api.py`, fixtures
  geradas no R 4.4.2 em `tests/data`): 12 pares série × padrão iguais a 1e-12 (uma e duas
  bandas, datas nubladas, padrão dentro de quatro anos de série).
- Padrões como `pandas.Series`/`DataFrame` indexados por datas ou `DataArray`; cubo
  `(time[, band], y, x)` (bandas pelo nome), arquivo ou um pixel. Resultado: `label`
  (1.., 0 sem valor, nomes no `flag_meanings` que o `zeit.plot` agora lê para a legenda),
  `distance`, `distances (pattern, y, x)` e os próprios padrões (`pattern_value`,
  `pattern_time`), que o `save_raster` pula (variáveis sem `y`/`x`) e o
  `zeit.plot(cube, fit=resultado)` usa para desenhar o melhor padrão alinhado à série do
  pixel clicado (`_twdtw_api.match`).
- `zeit.smooth(data, *, method="whittaker"|"savgol", lmbda, weights, window, polyorder,
  nodata, chunks, n_jobs)`: Whittaker novo em C++ (`src/whittaker.cpp`, Cholesky de banda
  2) com diferenças divididas para datas irregulares, medidas em passos medianos (numa
  série regular é o clássico, igual ao `apply_whittaker_filter`), NaN com peso 0 (as
  lacunas são preenchidas) e `weights`; Savitzky-Golay do scipy com as lacunas
  interpoladas antes. Mantém dims, datas e georreferência; inteiros com NoData voltam ao
  tipo. `zeit.plot(cube, fit=suavizado)` desenha a curva.
- `zeit/twdtw.py` e `zeit/smooth.py` viraram `_twdtw.py` e `_smooth.py` (os nomes são as
  funções); `run_twdtw`, `run_twdtw_batch` e `apply_savgol_filter` saíram do `zeit`.
  Accessor: `cube.zeit.twdtw(...)`, `cube.zeit.smooth(...)`. Docs, tutorial (figura
  regerada), README, exemplo 15 e página de migração atualizados.

### 9b: TMASK, SNIC, classificação, filtros, água e regularização — **Feito** (0.42.0)

- `zeit.tmask(cube, green="green", swir="swir1", scale, nodata, chunks)`: bandas pelo nome,
  datas ordinais tiradas de `time`, `clear (time, y, x)` georreferenciado, lazy por blocos;
  o motor por pixel (`run_tmask_pixel`, sklearn Huber) é o mesmo. Mudança: observações sem
  dado agora são `False` (antes `True`). O sklearn passou a ser importado só no uso, e o
  `test_package` confere que `import zeit` não o carrega.
- `zeit.snic(cube, ...)`: `Dataset` com `labels (y, x)` georreferenciado, `means (segment,
  ...)` com as dims e coordenadas do cubo, `n_pixels` e centróides em coordenadas do mapa;
  `snic_to_polygons` aceita o `Dataset` (transform, CRS e colunas nomeadas pelas
  coordenadas, `2022-01-01_ndvi`). Accessor `run_snic` virou `snic`.
- `zeit.train_classifier(dado, amostras, label=, model=, date=)` e `zeit.classify(dado,
  modelo, date=, probability=)`: atributos = o que o pixel tem fora de `y`/`x` (bandas,
  datas × bandas, mapas de um `Dataset`) ou, num resultado do CCDC com `date`, o modelo do
  segmento daquela data (coeficientes com o intercepto movido para a data, `a0 + c1 t`, e o
  RMSE; o `segment_at` saiu do `predict_image` para ser compartilhado). Amostras como
  pontos (`GeoDataFrame` ou arquivo), reprojetadas; modelo padrão RandomForest de 100
  árvores; `zeit_features_` no modelo para conferir e reordenar na predição. Saída `label`
  com `flag_meanings` e `probability (class, y, x)`. `classify.py` virou `_classify.py`
  (`train_ccdc_classifier`/`classify_ccdc_stack` saíram do `zeit`).
- Filtros (`apply_mmu_filter`, `apply_majority_filter`, `apply_bayesian_filter`): mapas
  (`DataArray`, numpy ou caminho) entram e saem do mesmo tipo, com georreferência e NoData;
  o `apply_mmu_filter` deixou de ler e gravar arquivos (a CLI `mmu-filter` continua igual).
- `extract_water_mask(segmentos, green=, swir=, threshold=)` no resultado do CCDC, pelo
  nível do primeiro segmento no meio dele (`a0 + c1 t`: o `a0` sozinho é o intercepto no
  ano 0, não uma reflectância). No formato numpy antigo, corrigido o bug documentado: o
  intercepto da banda b está em `4 + 9 b`, não `4 + 7 b`.
- `regularize_time_series` aceita qualquer entrada do `load_raster`, faz o medoide de cubos
  de uma banda e mantém CRS e NoData; o nome ficou (já era do padrão do cubo).
- Testes em `tests/test_cube_tools_api.py`; docs, tutoriais (TMASK, SNIC, CCDC,
  LandTrendr), README, exemplos 12, 14, 17 e 18 e página de migração atualizados.

### Tmask em C++ — **Feito** (0.43.0)

- `src/tmask.cpp` (`_core.tmask`): o mesmo modelo (`a0 + c1 t + a1 cos wt + b1 sin wt`) e os
  mesmos limiares (0,04 de reflectância), mas o ajuste robusto passou do `HuberRegressor`
  do sklearn (L-BFGS-B, impossível de reproduzir bit a bit) para o `robustfit` do MATLAB
  (bisquare, como no artigo e no `autoTmask` do CCDC), reaproveitando o `robust_fit` já
  validado do `ccdc.cpp` por um invólucro público (`robustfit_bisquare`), sem mexer nele.
- Medido (140 datas): 58 µs por pixel numa thread contra 11 ms do sklearn (~190×), 9 µs
  com 19 threads. Num cubo sintético com 15% de nuvens e 10% de sombras: 99,98% de
  concordância com o motor antigo; o C++ acertou todas as contaminações, o sklearn deixou
  passar 12 de 400 × 140.
- `tests/test_tmask_engine.py`: o `robustfit` contra uma porta Python independente do
  algoritmo do MATLAB (1e-8), nuvens e sombras injetadas, séries curtas e as convenções do
  `apply_tmask_stack`. O sklearn não é mais usado pelo Tmask.

## Testes em todas as plataformas e `load_raster(..., crs=, res=)` — **Feito** (0.44.0)

Antes da Fase 10, duas coisas pequenas: o CI só testava o código no Linux, e o "Para
depois" tinha o `crs=`/`res=`.

- **Tests** (`tests.yml`): Linux, Windows e macOS no Python 3.12, mais o 3.10 e o 3.14 no
  Linux (antes, só Linux 3.12). No Linux o torch vem do índice de CPU do PyTorch, sem os
  gigabytes de CUDA. Bugs como o do 0.37.1 (as DLLs do Python carregadas depois do
  rasterio no Windows) aparecem aqui, antes do PyPI.
- **Wheels** (`build_wheels.yml`): cibuildwheel 2.17 → 4.2.1, que passa a construir o
  cp313 e o cp314 (o 2.17 parava no cp312; quem usava o 3.13 compilava do sdist), empacota
  as DLLs do Windows com o delvewheel (o `vcomp140.dll` do OpenMP vai junto) e confere os
  wheels com o abi3audit. Cada wheel cp312 (manylinux, Windows e macOS) é instalado num
  ambiente limpo e testado com a suíte inteira: arquivos que faltem no pacote (o
  `viewer.js`), bibliotecas não empacotadas e o import fora da árvore do código aparecem
  aqui. Fora: free-threaded (`cp314t`), o cp315 (até o numba e o torch terem wheels) e os
  testes do musllinux (o torch não tem wheels para ele).
- **`load_raster(..., crs=, res=)`**: a grade que o `gdalwarp -t_srs crs -tr res` faria
  (`_warp.suggested_grid`): a extensão que cobre o dado no CRS novo (a sugerida pelo
  GDAL), células de `res` a partir do canto superior esquerdo ou a resolução sugerida; uma
  pasta cobre todos os arquivos, na resolução mais fina deles, como o gdalwarp com várias
  entradas. Depois é o mesmo warp do 8a (cada data com a própria máscara, lazy, por
  janela). Sem `crs`, o CRS do dado; o próprio CRS sem `res` devolve a grade como está.
  `like=` junto com `crs=`/`res=` é erro, e numpy pede `like=` antes. Conferido contra o
  gdalwarp 3.12 (a grade em sete casos, um arquivo e pasta, e os valores do bilinear bit a
  bit com `tolerance=0`); os testes guardam as grades do gdalwarp para o cubo de teste.
  Sem `-tap`: para alinhar fontes diferentes, a primeira com `crs=`/`res=` e as outras
  com `like=` ela.

## Fase 10: fechar a convenção do cubo — **Feito** (0.45.0)

Depois da Fase 9 ainda sobram pontas fora do padrão "uma função, qualquer entrada, saída
georreferenciada": o SOM (o único algoritmo do README que ainda é uma classe sobre numpy
cru), a CLI (que parou nos algoritmos das Fases 3–5), os decodificadores de QA e dois
módulos que o `load_raster` e o `regularize_time_series` já cobrem.

| Hoje | Depois |
| :--- | :--- |
| `zeit.ai.SOM(x, y, input_len)` + `train`/`predict` sobre `(n_amostras, n_atributos)` montado à mão; importar pede o torch (o `zeit.ai/__init__` carrega os modelos) | `zeit.som(dado, x=, y=, ...)`: atributos e amostragem do `train_classifier`, saída `Dataset` georreferenciado; a classe continua como motor |
| `som.filter_noisy_samples(X, y)` | `zeit.clean_samples(dado, amostras, label=)`: os pontos de volta com uma coluna `keep` (o `sits_som_clean_samples`) |
| CLI: `landtrendr`, `ccdc`, `bfast-monitor`, `bfast-lite`, `bfast`, `mann-kendall`, `mmu-filter` | mais `phenology`, `smooth`, `tmask`, `twdtw`, `snic`, `classify` e `som` |
| `qc_modis_summary`, `qc_modis_state`, `qc_sentinel2_scl` só numpy; a docstring do módulo aponta para o `run_phenology`, que saiu na Fase 5 | recebem e devolvem `DataArray` (dims, `time`, georreferência), prontos para o `weights=` do `zeit.phenology` e do `zeit.smooth` |
| `build_local_cube(pasta, regex, date_format)` | sai: `load_raster(pasta, pattern=, date_format=, recursive=True, chunks="auto")` |
| `zeit.preprocessor.cbers_to_landtrendr`, `cbers_to_ccdc` (fora do `__all__`, com `print`; o segundo grava um CSV de datas que o `zeit.ccdc` não precisa mais) | saem: `regularize_time_series(cubo, freq="YS", method="medoid")` e `zeit.ccdc(cubo)` |

### `zeit.som` e `zeit.clean_samples`

`zeit.som(data, *, x=3, y=3, sample=50000, num_iters=None, algorithm="online", sigma=1.0,
learning_rate=0.5, decay="linear_decay_to_zero", neighborhood="gaussian",
topology="rectangular", init="random", seed=42, nodata="auto", chunks=None, n_jobs=-1)`
em `zeit/_som_api.py`:

- Atributos pela mesma função do `train_classifier` (`_classify_api.features`): tudo o que o
  pixel tem fora de `y`/`x`. NoData como no resto (`"auto"`; num `Dataset` de mapas, só o
  NoData gravado, porque o 0 é valor em mapas como `n_breaks`). Treino numa amostra de
  `sample` pixels válidos (reprodutível por `seed`), predição em todos, lazy por blocos.
- Resultado: `label (y, x)` (1..x·y, 0 sem valor, `flag_meanings` `i_j`), `distance (y, x)`,
  `prototypes (neuron, ...)` com as dims e coordenadas do cubo, `n_pixels (neuron)`, as
  coordenadas `i`/`j` e o `quantization_error`. O `save_raster` grava `label` e `distance`.
- `zeit.plot(cube, fit=som)` desenha o protótipo do neurônio do pixel clicado.
- Paridade: com `sample=None`, os protótipos são os do motor bit a bit e o `label` é o
  `SOM.predict` + 1 (testado com os três `init`, batch e online, dois `decay`).
- **Padrões diferentes dos planejados**, decididos por medição:
  - `algorithm="online"`, não `"batch"`: numa cena sintética de três trajetórias, o batch
    numa grade pequena deixa neurônios vazios (um neurônio que não ganha nenhuma amostra é
    puxado para a média do vizinho e fica igual a ele): acertou 13 de 20 sementes no 3×1 e
    16 de 20 no 2×2, contra 20 de 20 do online em tudo. Em 50 mil amostras × 60 datas os dois
    levam ~0,6–0,8 s.
  - `decay="linear_decay_to_zero"`, não o `asymptotic_decay` do MiniSom: o padrão do
    MiniSom termina com 1/3 da taxa de aprendizado, e os protótipos ficam puxados pelas
    últimas amostras. Em 30 mil trajetórias de Rondônia (2×2): distância média 4532 contra
    5005, protótipos a até 474 da média dos seus pixels contra 955. O batch fica com os
    protótipos mais perto da média (195), mas com distância média maior (4645).
  - `init="random"`, não `"pca"`: na grade de um neurônio de largura (3×1) o `"pca"` do
    MiniSom é degenerado (`linspace(-1, 1, 1)`) e junta classes.
- Rondônia inteira (40 anos × 1671 × 1686, 30 mil amostras): 2,1 s em memória, 4,4 s lazy,
  mesmo resultado.
- O motor saiu de `zeit/ai/som.py` para `zeit/_som.py` (sem torch); `zeit.ai.SOM` continua.
  Accessor `cube.zeit.som(...)`.
- `zeit.clean_samples(data, samples, *, label, x, y, ...)`: o SOM nos atributos das amostras
  (grade padrão de ~5√n neurônios, a regra de Vesanto) e as amostras de volta, no CRS
  delas, com `neuron`, `neuron_class`, `purity` e `keep`. No exemplo 16 marca exatamente as
  64 de 1600 amostras com rótulo trocado.

### CLI

- `phenology`, `smooth`, `tmask`, `twdtw`, `snic`, `classify` e `som`, todos por um corpo só
  (`_run_cube_cli`): `load_raster` lazy com `--chunk-size`, `--jobs`, e uma chamada de
  `save_raster` para `<output_dir>/<prefix>.tif`. `--weights` (fenologia e suavização) lê
  um raster de pesos; `twdtw --patterns` lê um CSV `pattern,date,<valor>` (ou uma coluna
  por banda; padrões a partir de pontos ficaram de fora, o `zeit.twdtw` não os aceita);
  `snic --polygons` grava o `.gpkg`; `classify --samples ... --model rf.joblib` treina e
  salva, `classify --model rf.joblib` reaproveita; `som` grava também
  `<prefix>_prototypes.csv`.
- `tests/test_cli.py`: cada subcomando contra a função Python (não havia testes de CLI).
  `docs/cli.md` com as seções 8–14.

### QC, `build_local_cube` e `preprocessor`

- `qc_*` aceitam numpy, `DataArray` ou caminho e devolvem o mesmo tipo (um `DataArray` com
  as dims, datas e georreferência, lazy se era); NoData e NaN da QA pesam 0. Docstring do
  módulo corrigida.
- `build_local_cube` e `zeit/local.py` saíram (exemplo 20, tutorial de STAC e referência
  passaram ao `load_raster`; o caso do `test_local_cube` já estava no `test_io`).
- `zeit/preprocessor.py` saiu. Ao conferir o `regularize_time_series(freq="YS",
  method="medoid")` contra o `cbers_to_landtrendr`, apareceu um bug no medoide: uma data
  sem valor tinha distância 0 (o `sum` do xarray pula NaN) e virava o medoide do pixel.
  Corrigido (`skipna=False`); fora os empates, o composto é o do `cbers_to_landtrendr`.
- Sem página de migração: a documentação atual foi atualizada no lugar, e a página
  "Upgrading to the one-function API" (das Fases 1–9) saiu do site e do README.

## Fase 11: `zeit.ai` de cubo a mapa — **Feito** (0.46.0)

Hoje o `zeit.ai` tem os modelos (U-TAE, L-TAE, TempCNN, Siamese, ViT) como `nn.Module`
soltos, mais o `STACCubeDataset` e três perdas. O caminho entre um cubo e um mapa fica com o
usuário: os tutoriais começam de `X: (n_amostras, n_bandas, n_datas)` já montado, escrevem o
laço de treino e, na inferência, a georreferência se perde. É o oposto do resto do zeit.
O `STACCubeDataset` também tem problemas próprios: descarta as bordas que não cabem num
patch inteiro, troca NaN por 0, usa o dia do ano como posição (séries de mais de um ano
colidem) e devolve uma tupla, embora a anotação diga `dict`.

A meta é o mesmo fluxo do `train_classifier`/`classify`, com os modelos profundos:

```python
samples = zeit.ai.samples(cubo, "pontos.gpkg", label="classe")          # pixels ou patches
model = zeit.ai.train(zeit.ai.TempCNN, samples, epochs=50)              # laço pronto
mapa = zeit.ai.predict(model, cubo)                                     # Dataset georreferenciado
mapa.zeit.save("classes")
```

### O que foi feito

Tudo em `zeit/ai/pipeline.py`, exportado por `zeit.ai`: `samples`, `SampleSet`, `train`,
`predict`, `save` e `load`. Um adaptador por modelo diz como construí-lo a partir das
amostras e como chamá-lo; outros modelos continuam com o `SampleSet` e um laço próprio.

- **`samples(data, amostras, *, label, patch=None, split=0.2, split_by="block",
  block_size=64, seed, nodata)`**: pontos e polígonos rasterizados na grade do cubo (pontos
  no mesmo pixel contam uma vez). Modo pixel: `(time, band)` por pixel rotulado. Modo patch:
  uma janela por ponto ou polígono pequeno e janelas que cobrem os polígonos maiores, com
  todos os pixels rotulados dentro e `-1` no resto. Validação por blocos espaciais inteiros.
  Normalização por banda pelos quantis 2–98 do treino; o dado bruto fica no `SampleSet`
  (NaN) e cada item sai normalizado, com ausentes como 0. Par de imagens `(antes, depois)`
  para o Siamese (posições 0 e 1).
- **`train(modelo, amostras, *, epochs=50, batch_size=None, lr, weight_decay, loss="ce"|
  "focal"|função, patience=10, device="auto", seed, verbose, **model_kwargs)`**: a classe é
  construída com bandas, datas e classes das amostras; Adam; melhor época restaurada;
  `zeit_meta_` e `zeit_history_` no modelo. `epochs=0` só registra os metadados, para um
  modelo treinado num laço próprio.
- **`predict(modelo, data, *, batch_size=256, overlap=0.25, probability, device, nodata,
  chunks)`**: bandas pelo nome, normalização do treino. Modo patch: grade global de janelas
  (a última encostada na borda), probabilidades médias ponderadas por uma pirâmide que cai
  para as bordas da janela; lazy, cada bloco lê o próprio núcleo mais uma janela em volta e
  usa as janelas da grade global, então o mapa lazy é o mapa em memória (testado). Saída como
  a do `zeit.classify`, que agora delega para o `predict` quando recebe um modelo do
  `zeit.ai`.
- **`save`/`load`**: pesos, meta, histórico e a classe com os argumentos; `torch.load` com
  `weights_only=True`. Um modelo treinado como instância pede `model=` no `load`.
- **`STACCubeDataset`** corrigido: as janelas cobrem as bordas (a última encostada), cubos
  menores que uma janela dão uma janela com NaN, posições em dias desde a primeira data,
  NaN mantido com uma máscara `valid`, itens como `dict` (com `row`/`col`).
- Testes em `tests/test_ai_pipeline.py` (11, ~20 s na CPU). Tutoriais (o geral e um por
  modelo), referência, README e os exemplos 03–06 (agora sintéticos, offline e de ponta a
  ponta) usam o caminho novo.

**Diferenças em relação ao plano, por medição ou por ler o código:**

- O `LightTAE` (porte do `sits_lighttae`) também fixa a linha do tempo na construção
  (`day_offsets` e um `LayerNorm((d_model, seq_len))`): como o TempCNN, pede o mesmo número
  de datas na predição. Só o U-TAE recebe as posições a cada chamada e classifica outras
  datas.
- `batch_size` padrão de 64 pixels, mas 8 patches: com poucos patches, lotes de 64 davam um
  passo por época. No cubo sintético com rótulos densos, o U-TAE pequeno passou de 33–64%
  para 90–95% em seis sementes só com isso.
- A parada antecipada só pode disparar depois de 50 passos do otimizador. A validação roda
  com as médias acumuladas do BatchNorm (momento 0,1), e até elas se acomodarem a perda de
  validação do U-TAE sobe enquanto o modelo aprende: com `patience=10` o treino parava na
  época 11 e restaurava a época 1 (37% no exemplo 04; 99,8% depois da correção). Junto, o
  último lote só é descartado quando tem uma amostra só (antes, `drop_last` jogava fora 4 de
  12 patches por época). Com as duas correções, o U-TAE com rótulos de ponto, que colapsava
  numa classe com a semente 2, ficou entre 98% e 100% nas quatro sementes testadas.
- Modelos de patch aprendem melhor com rótulos densos (polígonos): uma janela em volta de um
  ponto tem um único pixel rotulado. Está na documentação.
- `"tversky"` ficou de fora do `loss=` (o `TverskyLoss` é binário); `"focal"` é uma focal
  que ignora os pixels sem rótulo, e qualquer função `(logits, alvo)` serve.

## O medoide do `regularize_time_series` em C++ — **Feito** (0.47.0)

O `compute_medoid` (`_core.utils`), que ficou sem uso com a saída do `preprocessor`, passou a
fazer o `regularize_time_series(method="medoid")`: por `apply_ufunc` em cada período do
`resample` (lazy por blocos), com todos os pixels de um bloco numa linha só, para o OpenMP
dividir pixels. 60 datas × 4 bandas × 300²: 0,15 s contra 1,0 s do xarray (1 banda: 0,14 s
contra 0,31 s); lazy igual em memória.

- Comparado com a versão em xarray em 5,4 milhões de valores: as diferenças são só (1)
  empates, quando a mediana cai no meio de duas observações (número par de datas): o C++
  calcula em `float64` e fica com a primeira data; o xarray calculava em `float32` e o
  arredondamento decidia; e (2) pixels sem nenhuma observação com todas as bandas no
  período, que agora saem NaN (antes: a primeira data, com o buraco). Teste contra uma
  implementação direta em `float64`, valor a valor.
- Corrigido junto, nos dois métodos: o NoData de um cubo inteiro (Int16 com −9999) entrava
  nas medianas. Agora fica de fora, e o resultado volta ao tipo do cubo com NoData nos
  períodos vazios.

## Objetivo das próximas fases: carregar, rodar, exportar, **validar**

Com as Fases 1–11 o fluxo carregar → rodar → exportar está fechado para todos os
algoritmos. O que falta é o passo que todo artigo ou relatório de mudança pede: dizer
quanto o mapa acerta e quanta área mudou, com intervalo de confiança. Hoje só há o
`generate_landtrendr_accuracy_dashboard` (`zeit/validation.py`), que é um HTML só do
LandTrendr, sem desenho amostral nem estimativa de área. As Fases 12 e 13 fecham esse
ciclo; a 14 abre a frente de degradação florestal, que é o que o público do zeit (Amazônia,
Brazil Data Cube) mais monitora.

```python
lt = zeit.landtrendr(ndvi)
mapa = zeit.extract_events(lt)                                   # ou de zeit.ccdc, zeit.bfast...
pts = zeit.stratified_sample(mapa.yod, n=500)                    # desenho amostral
pts = zeit.plot(ndvi, fit=lt, samples=pts)                       # interpretar e rotular
acc = zeit.accuracy(mapa.yod, pts, reference="ref")              # Olofsson et al. (2014)
acc.area                                                         # área ajustada ± IC95
```

## Fase 12: um esquema só de eventos de mudança — **Feito** (0.48.0)

Cada algoritmo de mudança devolvia a mudança no próprio formato: vértices no LandTrendr
(`vertex_year`/`vertex_value`), `t_start`/`t_end`/`t_break` e coeficientes no CCDC,
`breakpoint`/`magnitude` no BFAST Monitor, índices de quebra no BFAST Lite e no BFAST.
Comparar algoritmos, validar ou combinar mapas pedia código diferente para cada um. O
`extract_events` já tinha o esquema certo, mas só lia o LandTrendr.

| Antes | Depois |
| :--- | :--- |
| `extract_events(lt)` só com o `Dataset` do LandTrendr (ou numpy de vértices) | `extract_events(resultado)` com o `Dataset` de `zeit.landtrendr`, `zeit.ccdc` (`band=`), `zeit.bfast_monitor`, `zeit.bfast_lite` e `zeit.bfast` |
| comparar dois algoritmos = código próprio | `zeit.agreement(mapa_a, mapa_b, ..., tolerance=1)` |
| combinar algoritmos = fora do zeit | receita na referência: os eventos empilhados como atributos do `train_classifier` (ensemble no estilo LCMS), testada |

### O que foi feito

- **As mesmas variáveis para todos:** `yod`, `date`, `magnitude`, `duration`, `pre_val`,
  `post_val`, `rate`, `dsnr`, com os mesmos tipos (o LandTrendr ganhou `date`). Convenção
  de tempo única, a do LandTrendr: `yod` é o ano da **última observação antes** da mudança
  e `date` a data da **primeira que a mostra**. Assim um desmatamento de fevereiro de 2005
  dá o mesmo `yod` num composto anual de julho (LandTrendr) e na série de 16 dias (CCDC,
  BFAST), e a comparação entre algoritmos não ganha um ano de viés.
- **Candidatos por pixel e uma escolha só** (`_select_event`, lazy por um peso one-hot como o
  `segment_at`): cada algoritmo vira uma pilha de eventos candidatos (mudança com sinal,
  valores antes e depois, ruído do ajuste, datas) e o `sort_by` escolhe igual para todos.
  - **CCDC:** cada quebra seguida de outro segmento; a mudança é o modelo do segmento
    seguinte menos o do anterior, os dois na data da quebra. Com `band=`, numa banda (com
    direção); sem, o comprimento do vetor de mudança nas `detection_bands` da rodada
    (`event_type="any"`), e o DSNR é o vetor padronizado banda a banda pelo RMSE. Uma
    quebra no fim da série, ainda sem modelo depois, não tem magnitude e fica de fora.
  - **BFAST Monitor:** a quebra, com a mediana dos resíduos do monitoramento e o `sigma`.
  - **BFAST Lite e BFAST:** cada quebra (de tendência, no clássico). Os motores em C++
    passaram a devolver a magnitude de cada quebra (no Lite, os dois modelos na primeira
    observação depois da quebra, para o sazonal se cancelar; no clássico, o salto da
    tendência de cada quebra, do qual o `magnitude` antigo é o maior) e o índice da
    primeira observação válida depois dela. Os resultados ganharam `magnitude_k`,
    `break_date_k` (Lite), `trend_magnitude_k`, `trend_break_date_k` (clássico) e
    `break_date` (Monitor), com as datas reais do cubo: o eixo `ts` do R (início + i/23)
    escorrega ~3 dias por ano das datas de 16 dias, e com nuvens a primeira observação
    depois da quebra não é `idx + 1`.
- `event_type="any"` novo para os algoritmos de quebra (padrão deles); `pre_val_threshold`
  só onde há valor antes (LandTrendr, CCDC com `band=`); `sort_by="dsnr"` no BFAST Lite
  pelo desvio padrão residual (`sqrt(rss / n_valid)`), indisponível no clássico.
- **`zeit.agreement`:** `yod` de consenso (o ano com mais mapas a até `tolerance` anos;
  empate: o ano que mais mapas dão exatamente, depois o mais antigo), `n_detected`,
  `n_agree`, `spread` e `agrees (map, y, x)`; mapas em grades diferentes dão erro apontando
  o `load_raster(like=)`.
- **Bug corrigido:** os `breakpoint_idx` do BFAST Lite e do BFAST sempre foram índices na
  série inteira (o C++ volta pelo `valid_rows`), mas a documentação dizia "entre as
  observações válidas" e o `zeit.plot` os tratava assim: com nuvens, a quebra era desenhada
  na data errada. Agora o `zeit.plot` usa o índice direto e desenha os eventos de quebra
  como uma linha na `date`.
- Testes em `tests/test_events.py` (13): quebras sintéticas conhecidas em cada algoritmo
  (data, ano, magnitude, direção), o vetor de mudança do CCDC, lazy igual a em memória,
  lacunas e `sort_by="newest"`, o mesmo esquema entre LandTrendr e BFAST, `agreement`
  (tolerância, desempates, grade), o ensemble pelo `train_classifier` e o viewer. O
  LandTrendr continua idêntico (só ganhou `date`).

## Fase 13: avaliação de acurácia e estimativa de área

As boas práticas de Olofsson et al. (2014) e o "Good Practices" do GFOI: amostra
estratificada pelo mapa, rótulos de referência interpretados, matriz de confusão
ponderada pela área de cada estrato, acurácias do usuário e do produtor e área ajustada,
todas com intervalo de confiança. No R isso é o `sits_sampling_design`,
`sits_stratified_sampling` e `sits_accuracy`; em Python não há nada no padrão do cubo.

### 13a: desenho amostral — **Feito** (0.49.0)

- `zeit.sampling_design(mapa, *, expected_ua=0.75, std_error=0.01, alloc="equal"|
  "proportional"|"neyman"|dict, min_per_stratum=50)`: tamanho total da amostra
  (Cochran, eq. 13 do Olofsson) e alocação por estrato, como `DataFrame` (estrato, área em
  pixels e em hectares a partir do transform, proporção, n). Estratos = valores do mapa;
  `yod` e outros mapas contínuos aceitam `bins=` (ex.: "mudança" × "sem mudança", ou um
  estrato por período).
- `zeit.stratified_sample(mapa, n=None, *, design=None, buffer=None, seed=42)`:
  `GeoDataFrame` de pontos nos centros dos pixels, no CRS do mapa, com `stratum` e o peso
  de inclusão. Lazy por blocos (um mapa nacional não precisa caber na memória: contagem
  por bloco, depois sorteio por bloco). `buffer=` evita pares de pontos vizinhos (fronteira
  de mudança).

### 13b: `zeit.interpret`, o modo de interpretação — **Feito** (0.50.0)

Uma função própria, não um parâmetro do `zeit.plot`: interpretar 500 pontos é outra tarefa
que explorar um cubo. É uma fila de pontos e não um pixel qualquer; devolve dados (os
rótulos são o produto); dura dias (salva sozinha e retoma); e mostrar o mapa e o ajuste do
algoritmo enviesa o intérprete (a interpretação de referência deve ser cega ao mapa). O
`zeit.plot` continua só mostrando; as duas funções dividem o motor do viewer (`Session`,
WebGL, série do pixel, basemap, janela fora do notebook) com layouts diferentes.

```python
pts = zeit.stratified_sample(mapa.yod, n=500)
s = zeit.interpret(cubo, pts, classes=["estável", "perda", "ganho"],
                   rgb=["red", "green", "blue"], save="referencia.gpkg")
acc = zeit.accuracy(mapa.yod, s)            # ou s.accuracy(mapa.yod)
```

`zeit.interpret(data, samples, *, classes, save=None, rgb=None, chips="year", fit=None,
map=None, blind=True, interpreter=None, basemap=None)`:

- **Tela por ponto:** à esquerda, a lista de pontos com o estado (feito, pulado, dúvida) e o
  progresso; no centro, a imagem centralizada no pixel com o slider no tempo e o basemap, e
  embaixo uma faixa de recortes em volta do ponto, um por ano (`chips=`; RGB com `rgb=`, o
  índice sem), como no TimeSync; à direita, a série do pixel (clique marca a data do
  evento) e o formulário: classe (teclas 1–9), confiança, comentário. Enter salva e vai
  para o próximo; setas navegam.
- **Cego por padrão:** com `blind=True`, o valor do mapa (`map=`) e o ajuste do algoritmo
  (`fit=`) ficam escondidos até o ponto ser rotulado.
- **Salva a cada rótulo** em `save=` (`.gpkg`, `.parquet` ou `.csv`); chamar de novo com o
  mesmo arquivo retoma de onde parou. Colunas `ref`, `ref_date`, `confidence`, `note`,
  `interpreter`, `labelled_at`, mais o que a amostra já tinha (`stratum`, peso).
- **Aba de revisão**, depois de rotular: matriz de confusão e acurácias (global, do usuário,
  do produtor, área ± IC95) ao vivo, pelos pesos do desenho amostral; clicar numa célula
  ("mapa: perda, referência: estável") filtra a lista para esses pontos, que podem ser
  reabertos e corrigidos.
- **Retorno:** um objeto `Interpretation` com `.samples` (o `GeoDataFrame`) e
  `.accuracy(mapa)`; no notebook o widget é exibido e o objeto atualiza ao vivo; num script
  abre a janela e bloqueia até fechar, como o `zeit.plot`.
- O `zeit.accuracy` aceita esse objeto ou qualquer `GeoDataFrame` com a coluna de
  referência (interpretado no QGIS, no Collect Earth, em campo).
- O `generate_landtrendr_accuracy_dashboard` sai, substituído por isso.
- Testes: a sessão sem navegador (pedidos `meta`/`sample`/`label` direto na `Session`,
  como os do viewer), salvar e retomar, o modo cego, e um teste de ponta a ponta no Edge
  headless rotulando três pontos pelo teclado.

### 13c: `zeit.accuracy` — **Feito** (0.49.0)

- `zeit.accuracy(mapa, amostras, *, reference="ref", strata=None, date_tolerance=None)`:
  o valor do mapa em cada ponto contra o rótulo; estratos do próprio mapa ou de `strata=`
  (outro mapa, quando a amostra foi estratificada por algo diferente do mapa avaliado).
- Resultado (um objeto com `__repr__` legível e `.to_dataframe()`):
  `confusion` (contagens e proporções de área), `overall`, `users`, `producers` (com erro
  padrão e IC95), `area` (área ajustada por classe em hectares, ± IC95) e a área mapeada
  ao lado, para mostrar o viés.
- `date_tolerance=` para mapas de data de mudança: acerto se a classe bate e a data do
  mapa está a até N anos (ou dias) da `ref_date`; acurácia da data à parte.
- Sem amostra estratificada (pontos de campo, por exemplo): matriz de confusão simples,
  com aviso de que a área não é estimável.
- Testes: os números do exemplo numérico do Olofsson et al. (2014, tabelas 8–10)
  reproduzidos; paridade com o `sits_accuracy` em fixtures geradas no R, como as do TWDTW;
  em mapa sintético com erro conhecido, a cobertura do IC95 perto de 95% em muitas
  sementes.

### 13a e 13c: o que foi feito (0.49.0)

Tudo em `zeit/_accuracy.py`: `sampling_design`, `stratified_sample`, `accuracy` e o objeto
`Accuracy`. Referência em `docs/api/validation.md` e tutorial "Accuracy & Area".

- **Estratos do mapa:** as classes (nomes do `flag_meanings`), intervalos (`bins=`) ou, num
  mapa de eventos (`extract_events`, `agreement`), "no change" e "change" (com `bins=`, um
  estrato por período do `yod`). Num mapa de eventos o 0 é o estrato "no change", não NoData.
- **Áreas pelo tamanho de cada pixel**, em hectares; num CRS geográfico, a área de cada
  linha na esfera autálica (a de um pixel de 30 m no Equador e a 30° S não é a mesma). As
  contagens por estrato e linha são uma passada lazy pelo mapa.
- **Sorteio independente dos chunks:** por estrato, `rng.choice` dos postos globais
  (linha a linha) e só as linhas sorteadas são lidas; mesma semente, mesmos pontos em
  memória ou lazy com qualquer chunk (testado).
- **Estimadores de Stehman (2014)** para amostra estratificada (médias de indicadores e
  razões, pesadas pela área de cada estrato), então os estratos não precisam ser as classes
  do mapa avaliado: `accuracy(mapa_b, pontos, strata=mapa_a)`. Com os estratos iguais às
  classes, são as eqs. 4–11 do Olofsson.
- **Paridade:** o exemplo numérico do Olofsson et al. (2014) (áreas 21.158 ± 6.158,
  11.686 ± 3.756, 285.770 ± 15.510 e 581.386 ± 16.282 ha; global 0,947 ± 0,018; usuário e
  produtor); o `sits:::.accuracy_area_assess` do sits 1.5.4 rodado no R 4.4.2 com as áreas
  no lugar do cubo (`tests/data/make_accuracy_sits.R`), igual a 1e-9 em dois casos; a
  variância do produtor contra a eq. 7 escrita à parte (o sits não dá os erros padrão das
  acurácias). Numa amostra estratificada por um mapa avaliando outro, os IC95 cobriram a
  acurácia verdadeira em ~95% de 120 sementes.

**Diferenças em relação ao plano:**

- Sem correção de população finita, como o Olofsson e o sits (com ela os números não batiam
  com os deles; num mapa de milhares de pixels ela é desprezível).
- `date_tolerance` é uma medida à parte (`acc.date`: a fração dos pontos que o mapa e a
  referência chamam de mudança com os anos a até N de distância, e a diferença média), e
  não muda a matriz: misturar data e classe na mesma matriz exigiria inventar uma classe.
- Sem `buffer=` no sorteio: rejeitar vizinhos quebraria a independência dos chunks e a
  probabilidade de inclusão igual dentro do estrato. Fica para depois, se fizer falta.
- `alloc` também aceita `"neyman"`; `min_per_stratum` tira os pontos dos estratos grandes
  para manter o `n` total (a recomendação do Olofsson de 50–100 para classes raras).
- Pontos sem `stratum` são pesados como amostra estratificada pelo mapa, com aviso (certo
  para amostra aleatória simples ou estratificada pelo mapa, não para pontos escolhidos).

### 13b: o que foi feito (0.50.0)

- `zeit/_plot/_interpret.py`: `InterpretSession` (uma `Session` do viewer com os pedidos
  `points`, `point`, `label` e `review`), `Interpretation` e `zeit.interpret`. No navegador,
  `interpret.js` monta o mesmo `Viewer` e acrescenta a fila, o formulário, a faixa de
  recortes e a revisão; como o anywidget carrega um módulo só, `viewer.js` e `interpret.js`
  viajam juntos (`interpret_bundle`), no widget e na janela (`show_window(kind="interpret")`,
  que serve também `interpret.js`/`interpret.css`). O `viewer.js` ganhou só o evento
  `chart` e a escala do gráfico, para o que se desenha por cima.
- **Recortes:** a mediana de cada ano (ou mês, ou cada data) numa janela de `chip_size`
  em volta do ponto, com as cores do mapa; completados com NoData na borda dos dados, para
  o ponto ficar sempre no meio. Um clique num recorte mostra aquela imagem.
- **Formulário:** classe (1–9), data (clique no gráfico ou `d` na imagem mostrada),
  confiança (`h`/`m`/`l`), nota; Enter salva e vai ao próximo sem rótulo, `s` pula,
  `n`/`p` navegam. Um clique num ponto do mapa vai até ele. O mapa fica centrado no ponto
  enquanto o usuário não o mover (também quando a janela muda de tamanho).
- **Salvar e retomar:** cada rótulo regrava o arquivo (`.gpkg`, `.geojson`, `.parquet`;
  por um temporário e `os.replace`); o mesmo `save=` retoma a sessão.
- **Cego:** o valor do mapa e o ajuste do algoritmo aparecem depois do rótulo; a revisão,
  depois de todos os pontos. A revisão é o `zeit.accuracy` com os pontos rotulados, mais a
  matriz em pontos, cujas células filtram a lista.
- `generate_landtrendr_accuracy_dashboard` e `zeit/validation.py` saíram; o exemplo 19
  virou o fluxo inteiro (mapa, amostra, rótulos, acurácia: o mapa dá 538 ha de perda, a
  amostra estima 680 ± 70 ha, a área verdadeira é 675 ha).
- Testes em `tests/test_interpret.py`: a sessão sem navegador (fila, ponto cego e
  revelado, recortes, rótulos inválidos), salvar e retomar, a revisão contra o
  `zeit.accuracy`, as opções (`rgb`, `band`, `series`, `chips`, `blind=False`), o widget, e
  no Edge headless o ponto centrado, três pontos rotulados pelo teclado, um recorte clicado
  e a revisão esperando os rótulos.

**Diferenças em relação ao plano:** `.csv` ficou de fora do `save=` (perderia o CRS); a
confiança é `high`/`medium`/`low` em vez de um número; `band=` e `zoom=` novos.

## Fase 14: degradação florestal (SMA, NDFI e CODED) — **Feito** (0.51.0)

O zeit detecta bem desmatamento (perda forte e permanente), mas degradação (corte
seletivo, fogo de sub-bosque) é sutil e curta, e quem a mede usa frações de mistura
espectral e o NDFI (Souza et al. 2005), não NDVI. O `compute_indices` hoje tem NDVI, EVI,
SAVI, kNDVI, NBR, NDMI, NDWI e MNDWI, e nada no zeit faz unmixing.

- **`zeit.unmix(cube, endmembers="souza2005"|DataFrame, *, bands=None, sum_to_one=True,
  nonneg=True, shade=True)`**: frações por pixel e data (`(time, endmember, y, x)`) e o
  `rmse` do ajuste. Motor em C++ (mínimos quadrados não negativos, Lawson–Hanson, com a
  restrição de soma 1 por linha aumentada), OpenMP por pixel, lazy por blocos. Endmembers
  padrão GV, NPV, solo e nuvem do Souza et al. (2005) para Landsat; Sentinel-2 pelas bandas
  equivalentes (a confirmar com a literatura antes de virar padrão).
- **NDFI** no `compute_indices`: `(GVs − (NPV + Soil)) / (GVs + NPV + Soil)`, com
  `GVs = GV / (1 − Shade)`; escala −1..1 (ou 0..200 como no Imazon, `scale=`). Lido pelo
  nome como os outros índices (`compute_indices(cube, ["NDFI"])`).
- **`zeit.coded(cube, *, monitor_start, ...)`**: o CODED (Bullock et al. 2020), CCDC sobre o
  NDFI com regras próprias de detecção (quedas curtas que se recuperam contam como
  degradação, quedas permanentes como desmatamento). Reaproveita o motor do `zeit.ccdc`;
  saída no esquema da Fase 12 com uma variável `class` (degradação, desmatamento, sem
  mudança), então a Fase 13 valida sem código novo.
- Paridade: o unmixing contra o `scipy.optimize.nnls` em pixels aleatórios; o CODED contra
  a implementação de referência do GEE (fixtures exportadas de pixels de Rondônia).
- Exemplo e tutorial em Rondônia: frações, NDFI, o CODED, e a área de degradação estimada
  com a Fase 13.

### O que foi feito (0.51.0)

- **`zeit.unmix`** (`zeit/_sma.py`, motor `src/sma.cpp`): mínimos quadrados totalmente
  restritos (Heinz & Chang 2001), o NNLS de Lawson–Hanson no sistema com a linha da soma 1
  (peso 1000), OpenMP por pixel e data, lazy. Endmembers `"souza2005"`: os que o CODED usa
  (o `cdd_params.yaml` do repositório bullocke/coded: GV, shade, NPV, soil do Souza et al.
  2005 e a nuvem do próprio CODED), para azul, verde, vermelho, NIR, SWIR1 e SWIR2; ou uma
  tabela própria. Escala automática (×10000 ou 0–1), máscara pela fração de nuvem.
- **NDFI**: variável do `unmix` e índice do `compute_indices` (que passou a achar uma banda
  pelo próprio nome do papel, `swir1`) e dos downloads do Earth Engine (pelo `unmix` do GEE).
- **`zeit.coded`** (`zeit/_coded.py`, motor `src/coded.cpp`): a versão do artigo (v0, o
  `cdd_simple.py`): modelo de treino (constante + harmônico anual, RMSE), monitoramento
  pelos resíduos normalizados (`consec` seguidos além de `thresh` RMSEs abaixo do modelo),
  um modelo novo nos `min_years` depois de cada mudança, e floresta ou não pelos modelos:
  Random Forest nos coeficientes (NDFI e frações) com pontos de treino, como no CODED, ou o
  NDFI médio do modelo contra `forest_ndfi`. Saída com `t_change`, `type` (degradação,
  desmatamento, perturbação sem classe), `ndfi_change` e o mapa `strata` (floresta, não
  floresta, degradação, desmatamento) com `flag_meanings`, pronto para o `sampling_design`.
  `extract_events` e `zeit.plot(..., fit=)` leem o resultado; CLI `zeit coded`.
- Exemplo 21 e tutorial "Forest Degradation (CODED)": o mapa dá 51 ha de degradação (os
  cortes leves escapam), a amostra estima 56 ± 6 ha, os verdadeiros são 54 ha.
- Testes em `tests/test_coded.py` (11): o NNLS contra o `scipy.optimize.nnls` (500 sistemas,
  1e-9), frações recuperadas de misturas conhecidas, o `unmix` (soma 1, máscara de nuvem, lazy,
  escalas, endmembers próprios), o NDFI, o motor contra uma implementação do algoritmo em
  Python (200 séries com quedas e lacunas, mais de 50 mudanças, 1e-9), o `coded` numa cena
  sintética (corte seletivo → degradação, corte raso → desmatamento, com e sem pontos de
  treino, lazy), a ligação com `extract_events`, `sampling_design`, `zeit.plot` e
  `compute_indices`, a CLI, e o ramo do Earth Engine com uma imagem falsa.
- Bug achado no caminho (da Fase 12): `save_raster` de um `Dataset` com datas num `.tif`
  único falhava (o `extract_events` agora tem `date`); as datas viram ano decimal também
  empilhadas.

**Diferenças em relação ao plano:**

- Sem paridade com o GEE: não há conta do Earth Engine neste ambiente, e o código das
  versões 1 e 2 do CODED (que usam o CCDC do GEE no monitoramento) não está no repositório,
  só no módulo do GEE. Implementei a versão do artigo, que o `cdd_simple.py` descreve por
  inteiro, e a conferi contra uma implementação independente em Python. As versões 1/2
  dão resultados "parecidos, mas não idênticos", segundo a própria documentação.
- `forest_ndfi=0.5` (sem pontos de treino) é escolha do zeit, não do CODED: o modelo depois
  de um corte seletivo cobre a queda e a recuperação, e o NDFI médio dele fica entre o de
  floresta fechada (~0,85) e o de pasto (< 0). Com pontos de treino, a Random Forest decide.
- Endmembers de Sentinel-2 ficaram de fora: não há um conjunto publicado que eu possa citar
  com segurança; uma tabela própria funciona (`endmembers=DataFrame`).

## Fase 15: embeddings de satélite (TESSERA e AlphaEarth) — **Feito** (0.52.0, 15a–15d)

Modelos de fundação já resumem um ano inteiro de imagens num vetor por pixel, e dois
desses produtos estão prontos, globais e abertos, com a mesma forma:

| | [TESSERA](https://geotessera.org/) (Feng et al. 2025) | AlphaEarth Foundations (Google Satellite Embedding) |
| :--- | :--- | :--- |
| Granularidade | pixel, 10 m | pixel, 10 m |
| Dimensões | 128 | 64 (vetores de comprimento 1) |
| Tempo | anual, 2017–2025 (v1.1) | anual, 2017–2025 (o registro da AWS ainda diz 2018–2024) |
| Sensores | Sentinel-1 e Sentinel-2 | Sentinel-1, Sentinel-2, Landsat e outros |
| Armazenamento | Zarr v3, int8 × escala por pixel, um grupo por zona UTM | COGs int8 por ano e zona UTM; Earth Engine |
| Acesso | biblioteca `geotessera` (MIT, Python 3.12+) | Source Cooperative/AWS sem conta (`aef-loader`); GEE |
| Licença | CC0 (a confirmar) | CC-BY 4.0 (atribuição a Google e Google DeepMind) |

Os dois já são a convenção de cubo do zeit: um cubo anual georreferenciado de 64 ou 128
bandas. Com ele carregado, quase tudo o que existe roda sem código novo: classificação
few-shot (o uso principal dos dois artigos) pelo `train_classifier`/`classify`, validação
pela Fase 13, agrupamento e limpeza de amostras pelo `som`/`clean_samples`, segmentação pelo
`snic`, modelos neurais pelo `zeit.ai`. O que falta é a entrada, um jeito de olhar dezenas
de bandas, a busca por similaridade e a mudança entre anos. E, com dois produtos e os
algoritmos clássicos, comparar quem vê o quê.

```python
emb = zeit.load_embeddings("aoi.gpkg", source="tessera", years=range(2018, 2025))
aef = zeit.load_embeddings("aoi.gpkg", source="alphaearth", years=range(2018, 2025))
zeit.plot(emb)                                                  # PCA em RGB, igual em todos os anos
modelo = zeit.train_classifier(emb.sel(time="2024"), pontos)    # few-shot: 128 features por pixel
mapa = zeit.classify(emb.sel(time="2024"), modelo)
parecido = zeit.similarity(emb, pontos_de_mineracao)            # "ache mais lugares como este"
mud = zeit.extract_events(zeit.embedding_change(emb))           # esquema da Fase 12
zeit.agreement(mud, zeit.extract_events(zeit.embedding_change(aef)),
               zeit.extract_events(zeit.landtrendr(ndvi)), tolerance=1)
```

**Princípios:**

- **Uma função, um adaptador por fonte.** `zeit.load_embeddings(..., source=)` devolve o
  mesmo cubo para qualquer produto; o que muda de um para outro (desquantização, máscaras,
  layout, autenticação) fica no adaptador. Tudo o que vem depois (15b, 15c) não sabe de
  qual produto o cubo veio.
- **Envolver os leitores oficiais, não reimplementar o acesso.** O layout do store do
  TESSERA já mudou duas vezes em 2026 (tiles NPY, depois um store por ano, depois o store
  único com `time`), e a API de tiles/NPY está marcada para sair. O `geotessera` resolve
  store, versão, variante e zona; o zeit monta o cubo lazy no próprio padrão. Dependência
  opcional: `pip install zeit-cdts[tessera]`, com uma mensagem clara quando falta
  (explicando o Python 3.12+). O AlphaEarth são COGs com VRTs, que o rasterio já lê.
- **Seguir a convenção geo-embeddings do Zarr** (os atributos `geoemb:`, que o TESSERA já
  adota): um store que a siga entra sem adaptador próprio (15e).

### 15a: `zeit.load_embeddings` e o adaptador do TESSERA

`zeit.load_embeddings(region=None, *, source, years, like=None, crs=None,
resolution=None, resampling="nearest", version=None, variant=None, depth=None,
dequantize=True, water=False, chunks="auto", cache_dir=None)` devolve um `DataArray`
`(time, band, y, x)` georreferenciado, `band` = `"A00"`..`"A127"` (os nomes que o Earth
Engine usa para o AlphaEarth, `"A00"`..`"A63"`), `time` = 1º de janeiro de cada ano (como
os compostos anuais).

Comum a todas as fontes:

- **Região** como no resto do zeit: bounds, geometrias, arquivo vetorial (`clip=` do
  `load_raster`), ou `like=` um cubo/raster, cuja grade é usada.
- **Lazy sempre.** Um tile MGRS (110×110 km) do TESSERA dá ~62 GB por ano em float32 (~15 GB
  em int8). A desquantização fica dentro do grafo dask, chunk a chunk, alinhada aos chunks
  do armazenamento. `dequantize=False` devolve o int8 (e as escalas, quando houver), para
  guardar barato; o `load_raster` desquantiza quando o lê de volta.
- **Várias zonas UTM:** uma região dentro de uma zona sai no CRS dela. Uma região que cruza
  zonas pede `crs=` (ou `like=`), e cada zona é reprojetada e o mosaico montado; senão, erro
  apontando as zonas. `resampling="nearest"` por padrão: interpolar embeddings cria
  vetores que o modelo nunca produziu. `like=cubo_landsat` (30 m) usa `"average"`, porque a
  média dos embeddings de 3×3 pixels é uma agregação razoável, a mesma que os trabalhos
  com embeddings fazem para mudar de escala.
- **A fonte viaja com o dado.** Os dois artigos avisam que embeddings de produtos ou
  versões diferentes não se misturam (treinar num e prever noutro). Isso vira regra do
  zeit: `attrs` `embedding_source`, `embedding_version`, `embedding_variant` (e a licença,
  para a atribuição do CC-BY); o `save_raster` grava nos metadados (`ZEIT_EMBEDDING`) e o
  `load_raster` lê de volta; o `train_classifier` e o `zeit.ai.train` guardam no modelo; o
  `classify`/`predict` recusam outra fonte ou versão com uma mensagem dizendo qual era qual.
- **Algoritmos que não fazem sentido recusam.** Embeddings já são resumos anuais, sem sinal
  intra-anual nem unidade física: `ccdc`, `bfast*`, `phenology`, `landtrendr`, `twdtw`,
  `regularize_time_series`, `compute_indices` e `unmix` dão erro claro quando o cubo tem
  `embedding_source` (em vez de rodar e devolver lixo).
- **Pontos de treino:** medir se o `train_classifier` num cubo lazy lê só os chunks dos
  pontos. Se não ler, um caminho por pontos no adaptador (no TESSERA, o `sample_points` do
  `geotessera`, uma leitura em bloco por zona), sem montar a região.

Do TESSERA (`source="tessera"`):

- Store, versão e variante pelo `geotessera` (`version="v1.1"` por padrão, como ele
  recomenda); int8 × escala por pixel; escala `NaN` (água) ou `+inf` (terra ainda sem dado)
  viram NaN.
- **`water=True`** acrescenta a máscara de água (escala `NaN`) como coordenada `(y, x)`;
  vem de graça e serve de máscara para o resto do zeit.
- **Matryoshka (v2):** `depth=k` pega só as primeiras k dimensões (os stores v2 são
  treinados para isso). Na v1.1, `depth=` dá erro.

Testes: sem rede, contra um store Zarr falso com o mesmo layout (int8, escalas com `NaN` e
`+inf`, duas zonas UTM, anos com zeros), criado numa fixture: desquantização, máscaras,
mosaico entre zonas, `like=` com média, `depth=`, lazy igual a em memória, ida e volta pelo
`save_raster`/`load_raster`, a recusa de fonte ou versão trocada no `classify` e a recusa
dos algoritmos. Um teste com rede, opcional (marcado), lendo uma região pequena de verdade.

### 15b: olhar e buscar: PCA no `zeit.plot` e `zeit.similarity`

- **`zeit.plot(emb)`** mostra por padrão os três primeiros componentes de uma PCA em RGB
  (como o `visualize` do `geotessera`). A PCA é ajustada **uma vez**, numa amostra de pixels
  de todos os anos, e aplicada a todos: assim a mesma cor quer dizer o mesmo embedding em
  2018 e em 2024, e o slider no tempo mostra mudança de verdade. Estiramento por percentis
  fixos pelo mesmo motivo. O clique num pixel mostra, em vez de dezenas de séries, a
  distância (cosseno) de cada ano ao anterior, a mesma série da 15c. `rgb=["A00", "A05",
  "A10"]` continua mostrando bandas escolhidas.
- **`zeit.similarity(emb, ref, *, by=None, metric="cosine")`**: `ref` são pontos ou
  polígonos (ou um vetor); a referência é a média dos embeddings deles, e o resultado é a
  similaridade de cada pixel a ela, `(time, y, x)` ou `(y, x)`. Com `by=` uma coluna, um mapa
  por valor dela (`(class, y, x)`). Com uma referência de um ano e o cubo de vários, mostra
  onde aquilo aparece em cada ano (mineração, pivôs, desmatamento novo). Lazy, numba por
  bloco. No AlphaEarth os vetores já têm comprimento 1, e o cosseno é o produto escalar.
- Testes: a PCA igual em todos os anos (mesmo vetor, mesma cor), o widget com 128 bandas, a
  similaridade contra uma conta em numpy, `by=`, lazy.

### 15c: mudança pelos embeddings, no esquema da Fase 12

- **`zeit.embedding_change(emb, *, metric="cosine", baseline="previous")`**: `Dataset` com a
  distância de cada ano ao anterior (`baseline="previous"`), ao primeiro (`"first"`) ou a um
  ano dado, `(time, y, x)`, mais o ruído de cada pixel (a mediana das distâncias entre anos,
  robusta a uma mudança só).
- **`extract_events`** lê esse resultado: um candidato por par de anos, `magnitude` = a
  distância, `dsnr` = distância / ruído, `event_type="any"`, `pre_val`/`post_val` vazios (não
  há um valor físico). Convenção de tempo da Fase 12: o embedding do ano Y é o primeiro que
  mostra a mudança, então `yod` = Y − 1 e `date` = Y-01-01. Uma mudança no meio do ano
  aparece em parte em Y e em parte em Y + 1, então a comparação com outros algoritmos pede
  `tolerance=1` (documentar).
- Com isso, `agreement` compara o TESSERA, o AlphaEarth, o LandTrendr, o CCDC, o BFAST e o
  CODED, e a Fase 13 valida sem código novo.
- Testes: mudanças sintéticas conhecidas (um pixel que troca de vetor num ano dá aquele
  `yod`, os estáveis não), o `dsnr`, o esquema igual ao dos outros algoritmos, o `agreement`
  com o LandTrendr e o `sampling_design` sobre o resultado.

### 15d: o adaptador do AlphaEarth (Google Satellite Embedding)

- **`source="alphaearth"`** lê os COGs abertos do Source Cooperative/AWS (`tge-labs/aef`,
  sem conta nem custo), por ano e zona UTM. Os COGs estão gravados de baixo para cima: a
  leitura passa pelos VRTs que eles publicam, como a própria documentação pede. O
  `aef-loader` é a referência do layout; como são só COGs e VRTs, o rasterio que o zeit já
  usa dá conta, sem dependência nova.
- **`backend="gee"`**: o mesmo produto pela coleção do Earth Engine
  (`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`), pelo `zeit.gee`, para quem já usa o GEE ou
  precisa do ano mais recente antes de ele chegar ao espelho aberto.
- int8 com uma desquantização fixa (sem escala por pixel) e um valor de NoData; vetores de
  comprimento 1. `depth=` e `water=` dão erro (não existem nesse produto).
- `attrs` com a licença e a atribuição pedida pelo CC-BY ("Google e Google DeepMind"), que o
  `save_raster` grava.
- Exemplo e tutorial em Rondônia, no período em que os dados se sobrepõem (2017 em diante):
  os dois produtos lado a lado na PCA; classificação few-shot com os mesmos pontos em cada
  um, e as acurácias comparadas pela Fase 13; a mudança pelo TESSERA, pelo AlphaEarth, pelo
  LandTrendr e pelo CODED no `agreement`, e a área de mudança estimada.
- Testes: COGs falsos de baixo para cima com um VRT na fixture (a orientação certa no
  cubo), a desquantização contra a fórmula, NoData, duas zonas, o ramo do GEE com uma
  imagem falsa (como no CODED), e um teste com rede opcional.

### 15e: qualquer store na convenção geo-embeddings (fica para depois)

- `source=` um caminho ou URL `.zarr`: o adaptador lê os atributos `geoemb:` (dimensões,
  quantização, `scale_array`, `nodata`, `spatial_layout`, fontes, versão) e monta o cubo sem
  código próprio do produto. O adaptador do TESSERA passa a ser um caso disso mais o
  `geotessera` para achar o store.
- Só quando a convenção estiver ratificada e houver um segundo produto que a siga; até lá,
  fica o desenho.

### 15f: cópias compactas (int8) — **Feito**

- `save_raster(emb, path, compact=True)` (e `--compact` no `zeit embeddings` e no
  `zeit fetch embeddings`) grava um GeoTIFF/COG int8, NoData −128, deflate + predictor 2,
  com a tag `ZEIT_EMBEDDING_ENCODING` (separada da `ZEIT_EMBEDDING`, para não vazar para os
  `attrs`). `load_raster` decodifica de volta, lazy, para o mesmo cubo float32 com NaN e os
  `embedding_*`.
- `aef-int8` (`embedding_source == "alphaearth"`): as mesmas bandas do float32, na curva do
  produto, `v = sign(x)·round(√|x|·127,5)`; ida e volta exata nos valores nativos.
- `scaled-int8` (o resto): por pixel e data, as D dimensões e uma banda `scale` com o código
  `c = ceil(8·log2(m/127))`, `x = q·2^(c/8)`; erro ≤ 2^(c/8)/2 (~0,43% do máximo do pixel);
  T·(D+1) bandas. TESSERA: 129 B por pixel e ano (512 em float32); AlphaEarth: 64 B (256).
- O Janus pode ler esse formato depois (as fórmulas estão no tutorial de embeddings).
- `zeit/_compact.py`; testes em `tests/test_embeddings_compact.py`.

### A verificar antes de começar: o que se achou

- TESSERA: o `open_zone` do `geotessera` (0.11) devolve um `Dataset` lazy, mas com chunks do
  dask do tamanho de um shard inteiro (`(1, 128, 4096, 4096)`, 2 GB em int8) e baixando a
  coordenada `y` da zona inteira (1,8 milhão de valores, 15 MB): 12 s para abrir. O zeit usa o
  `geotessera` só para achar o store (`zarr_store_url`, `dataset_for_location`) e abri-lo
  (`zarr_store`, com as novas tentativas e a leitura direta do bucket), e lê os arrays com o
  `zarr`, em blocos de 512 × 512 alinhados aos shards, com as coordenadas pelo
  `spatial:transform`: 5 s para abrir.
- TESSERA: o padrão é a v1.1 `dclimate`, um store Zarr no Source Cooperative
  (`tessera/tessera/zarr/v1.1-dclimate`, 2017–2025, com o `geoemb:`); as escalas são
  `(time, y, x)`. Na v1.1, `NaN` na escala é "sem dado na origem"
  (`geotessera:mask_source: source_nodata`, `geoemb:landmask: false`), não água: água e
  lacuna não se distinguem. Os grupos `utmNN` guardam o hemisfério sul no CRS norte, com
  northings negativos. Há também `s1_*`/`s2_*` com as contagens de observações por pixel e
  ano (não lidas por enquanto).
- TESSERA: licença CC0 para embeddings e pesos (README do projeto, que pede a citação); o
  CC-BY-SA do registro da AWS é do espelho de lá.
- AlphaEarth: 2017–2025 no índice do espelho aberto (302.466 arquivos); a desquantização
  `sign(v) · (v / 127,5)²` e o NoData −128 estão no README do espelho e conferem (vetores de
  comprimento 1,000 ± 0,01); os VRTs cobrem cada arquivo (um `VRTWarpedDataset` que só inverte
  as linhas); a coleção no GEE é `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`; os arquivos de uma
  zona estão numa grade comum de 10 m.

### O que foi feito (0.52.0)

- **`zeit.load_embeddings`** (`zeit/_embeddings.py`): região, anos, grade (`like=`,
  `crs=`/`res=`), reamostragem `"auto"` (vizinho mais próximo; média a partir de células 1,5×
  maiores), corte pelos polígonos, identidade nos `attrs`. Um adaptador por produto devolve
  um cubo lazy por zona UTM; uma zona só fica como está, várias vão para uma grade pelo
  `to_grid` (`load_raster(like=)`) e se juntam.
- **TESSERA** (`zeit/_tessera.py`): o store pelo `geotessera` (dependência do zeit no Python
  3.12+; ele não roda em versões anteriores) ou um
  `store=` local sem ele; blocos lidos pelo `zarr` e desquantizados na leitura; `depth=` pelos
  arrays Matryoshka do `geoemb:depths`; região toda ao sul do equador sai no CRS UTM sul
  (as mesmas células), como Landsat e AlphaEarth; versão e variante do `geotessera` (ou do
  próprio store, para um espelho).
- **AlphaEarth** (`zeit/_alphaearth.py`): o índice (78 MB) baixado uma vez para
  `~/.cache/zeit/embeddings` e renovado a cada 30 dias; os COGs lidos pelo endpoint do bucket
  (não pelo gateway, que derruba pedidos sob carga), cada bloco lido e invertido (as mesmas
  células do VRT, conferido numa janela real); blocos de 1024 × 1024 alinhados aos dos
  arquivos e de 16 dimensões, que rodam em paralelo (cada banda é um pedido). `backend="gee"`
  baixa cada ano da coleção uma vez pelo `download_gee_image`.
- **Identidade:** `save_raster` grava `ZEIT_EMBEDDING`, `load_raster` lê de volta;
  `train_classifier` guarda em `zeit_embedding_`, `zeit.ai.samples` em `meta["embedding"]`;
  `classify` e `zeit.ai.predict` recusam outra fonte, versão ou variante. LandTrendr, CCDC,
  BFAST (os três), Mann-Kendall, fenologia, TWDTW, `smooth`, `tmask`, `unmix`, `coded`,
  `compute_indices` e `regularize_time_series` recusam um cubo de embeddings.
- **`zeit.similarity`** e **`zeit.embedding_change`** (`zeit/_embedding_tools.py`);
  `extract_events` lê o `embedding_change` (com `baseline="previous"`); a PCA do `zeit.plot`
  (`pca_rgb`) é ajustada uma vez em amostras de até 6 anos.
- **CLI** `zeit embeddings` (não estava no plano): baixa uma região para um GeoTIFF.
- Em Rondônia (5 × 5 km, 2017–2025, de um notebook na Europa): os dois produtos na mesma
  grade de 554 × 549 células em EPSG:32720; nove anos em 43 s (TESSERA) e 70 s (AlphaEarth).
  A distância mediana de um ano ao outro é 0,05–0,1 no TESSERA e 0,02 no AlphaEarth (cada
  produto tem sua escala). Com limiares de 0,3 e 0,2, os dois veem mudança em 6.459 dos
  mesmos pixels e concordam no ano (±1) em 6.326. Os dois mostram mais mudança de 2017 para
  2018 que nos outros anos.
- Docs: referência "Embeddings", tutorial "Embeddings (TESSERA, AlphaEarth)", CLI, README,
  instalação; exemplo 22 com os dados reais.
- Testes em `tests/test_embeddings.py` (18), sem rede: um store Zarr com o layout publicado
  (esparso, duas zonas, hemisfério sul no CRS norte, escalas `NaN` e `+inf`, um store v2 com
  `geoemb:depths`), uma cópia dos COGs de baixo para cima com o índice, o Earth Engine e o
  `geotessera` substituídos; a desquantização, as máscaras, lazy igual a em memória, o mosaico
  entre zonas, a média sobre células de 30 m, `depth=`, o índice baixado uma vez, a ida e volta
  pelo `save_raster`, as recusas, a similaridade, a mudança e seus eventos, a PCA e a CLI.

**Diferenças em relação ao plano:**

- `water=` saiu: na v1.1 a escala `NaN` não separa água de lacuna.
- O `geotessera` virou dependência do zeit (no Python 3.12+), não um extra: `pip install
  zeit-cdts` já lê os dois produtos. O AlphaEarth vem por padrão da cópia aberta (sem conta
  nem cota); o Earth Engine fica como opção, porque gasta a cota da conta.
- `dequantize=False` saiu: guardar em int8 economiza disco, mas pede um formato próprio de
  ida e volta; o float32 comprimido do `save_raster` basta por enquanto.
- `resolution=` virou `res=`, como no `load_raster`; `store=` (cópias locais, e os testes)
  e `backend=` são novos.
- O clique num pixel do `zeit.plot` mostra a série dos três componentes, não a distância de
  ano a ano (seria um `fit=` novo).
- Pontos de treino: um cubo lazy lê os blocos inteiros sob os pontos (uma leitura de pontos
  pelo `sample_points` precisaria de outro caminho no `train_classifier`). Os blocos lidos
  ficam num cache (`BlockCache`, int8 como baixados, até 1 GB, `ZEIT_EMBEDDING_CACHE_MB`),
  então classificar a mesma região em seguida não baixa de novo. O cache veio de medir o
  `zeit.plot` de um cubo lazy: a SVD da PCA leva 0,24 s, mas a amostra da PCA e depois os
  quadros baixavam o cubo duas vezes (~11 s cada, o limite do servidor: mais concorrência ou
  blocos menores não mudam nada). Com o cache, ~35 s viraram ~19 s, quase só o download.
- A recusa vale também para Mann-Kendall, `smooth`, `tmask` e `coded`.

## 1.0.0

Com as Fases 1–15 o zeit carrega, roda, exporta e valida com a mesma convenção do cubo em
todas as funções, e a API pública não mudou de forma desde a Fase 10. A 1.0 só declara isso:
a partir dela, versionamento semântico (uma minor acrescenta, um patch corrige, nenhum dos
dois muda o que uma chamada existente devolve; o que for sair avisa com
`DeprecationWarning` por pelo menos uma minor e só sai na próxima major). A descrição do
pacote no PyPI deixou de dizer "LandTrendr and CCDC tools", e o `pyproject.toml` ganhou
classificadores (`Production/Stable`) e palavras-chave.

## Fase 16: harmonizar Landsat e Sentinel-2 — **Feito** (1.1.0)

Uma série densa que mistura Landsat e Sentinel-2 tem um degrau onde o sensor muda: as bandas
do MSI não são as do OLI, e o CCDC e o BFAST leem o degrau como quebra. O HLS (Harmonized
Landsat Sentinel-2) resolve isso em várias etapas; a que cabe numa função sobre um cubo já
pronto é o ajuste de bandpass: uma reta por banda e por unidade do Sentinel-2.

```python
mixed = zeit.harmonize([s2, landsat])       # cada data do S2 pela sua unidade: S2A, S2B ou S2C
zeit.ccdc(mixed)
```

**Princípios:**

- **OLI como referência, como no HLS.** Landsat 8 e 9 ficam como estão (o HLS não ajusta um
  ao outro, e os estudos de underfly acham os dois consistentes). Sem `to=`: o HLS só publica
  a direção MSI → OLI, e inverter as retas para levar Landsat ao MSI seria um produto que
  ninguém valida.
- **Só coeficientes lidos da fonte.** Pesquisa nas fontes primárias antes de escrever o
  código: Guia do Usuário do HLS v2.0 (abr. 2026, Tabela 5, S2A/S2B/S2C), conferido com o
  v1.4 (Claverie et al. 2018; S2A e S2B idênticos) e o v1.5; Roy et al. (2016), Tabela 2
  (reflectância de superfície, OLS e RMA), pelo manuscrito do autor no PMC.
- **ETM+/TM só quando pedido** (`etm="rma"|"ols"`). As retas de Roy foram ajustadas em dados
  anteriores às coleções, e o próprio tutorial do Earth Engine que as popularizou hoje diz
  que, para o Collection 2 de superfície, elas não são recomendadas nem necessárias (FAQ do
  GEE). TM entra como ETM+, como no tutorial (não há retas próprias publicadas).

### O que foi feito (1.1.0)

- **`zeit.harmonize`** (`zeit/_harmonize.py`): o sensor de cada data pela coordenada
  `platform` que o `stackstac` traz do STAC (ou atributo, ou `sensor=` para todas as datas
  ou uma por data; nomes como `sentinel-2a`, `S2B`, `LANDSAT_8`, `LC08`, `LT05`). Os papéis
  das bandas pelos nomes de sempre (`coastal`/`B01`, `blue`/`B02`/`SR_B2`..., NIR estreito
  `nir08`/`B8A`), ou `bands=`. Reflectância em 0–1 ou × 10000 (`scale="auto"`), o tipo e o
  NoData mantidos (inteiros arredondados), lazy num cubo dask (só uma multiplicação e uma
  soma por `(time, band)`). Bandas sem reta (red edge, QA) passam como estão;
  `attrs["harmonized"]` diz o que foi feito, e um cubo harmonizado é recusado de novo. Um
  cubo de números digitais com `scale`/`offset` por cena (`build_time_series(dtype="uint16")`)
  é recusado: o intercepto está em reflectância e o offset do Landsat é −0,2.
- **Uma lista de cubos vira uma série** (`zeit.harmonize([s2, landsat])`): não estava no
  plano. Ao rodar o exemplo da doc em dados reais, o `xr.concat` dos dois cubos do Planetary
  Computer falhava: cada coleção traz coordenadas próprias por data (`s2:granule_id`...) e
  nomes de banda próprios (`B02` × `blue`). A lista casa as bandas comuns pelo papel e as
  nomeia por ele (`blue` ... `swir2`), mantém só as coordenadas comuns, confere a grade e
  ordena no tempo. Libya-4, jan.–mar. de 2023, com máscara de nuvem: 25 datas do S2 e 15 do
  Landsat 8/9 numa série de 40, em 1,7 s (lazy; 8 s para calcular um recorte de 20 × 20).
- **O NIR do Sentinel-2:** o HLS ajusta o B8A, que corresponde à banda 5 do OLI. O B08 (o
  `nir` do Earth Search) fica como está, com um aviso; `bands={"nir": ...}` diz que uma banda
  é o B8A. No ETM+ o NIR continua sendo ajustado (o aviso é só sobre as datas do Sentinel-2).
- **CLI** `zeit harmonize ENTRADA SAÍDA --sensor ...` (um nome, ou um por data).
- Testes em `tests/test_harmonize.py` (23): as tabelas contra os valores publicados, os
  nomes de plataforma, cada unidade do S2 pela sua reta, Landsat 8/9 intactos, o degrau
  sintético (OLI visto pelo inverso da reta do HLS) que volta ao OLI, ETM+/TM só com `etm=`,
  inteiros × 10000 com NoData, lazy igual a em memória, `sensor=` e imagem única, o B08, as
  recusas e a CLI.
- **Medido em dados reais** (Libya-4, deserto estável, 2022–2023, Planetary Computer: 21
  pares Landsat 8/9 × Sentinel-2 L2A com até um dia de diferença, mediana da área): o
  Sentinel-2 sai 5–14 % mais claro que o Landsat em todas as bandas. O ajuste de bandpass leva
  a diferença do azul de 0,030 a 0,021 e a do vermelho de 0,042 a 0,031, e quase não mexe no
  verde, no NIR e nos SWIR (SWIR2: 0,084 → 0,083). O resto vem das outras etapas do HLS:
  a mesma correção atmosférica (LaSRC) nos dois sensores, em vez de Sen2Cor × LaSRC, e a
  normalização de BRDF. A doc diz isso com os números, e aponta os produtos HLSS30/HLSL30
  quando o degrau importa.

**Diferenças em relação ao plano:**

- `to="landsat8"` saiu: só existe a direção MSI → OLI (acima).
- Dois bugs do `build_time_series` achados ao rodar o exemplo, com testes:
  - **`apply_cloud_mask=True` quebrava toda leitura de um cubo lazy desde a 0.25.0:** o nome
    da banda de QA ia ao `xr.apply_ufunc(..., dask="parallelized")` como argumento
    posicional, que o dask entrega como array numpy, e o `_clear_mask` falhava em
    `qa_band.lower()` (o xarray mostra isso como um `AttributeError: 'DataArray' object has
    no attribute 'values'`, que esconde a causa). Agora vai em `kwargs`.
  - A banda de QA era acrescentada à lista `bands` de quem chamava; chamar de novo com a
    mesma lista (S2 e depois Landsat) pedia a QA do outro sensor. Agora copia a lista.
- Achado no caminho (**corrigido na 1.4.0**, abaixo): `zeit.gee.harmonization.harmonize_oli_to_etm` diz
  usar Roy et al. (2016), mas os coeficientes (inclinações 0,9747, 0,9783, 0,9806, 1,0004,
  0,9859, 0,9888) não são nenhum dos de Roy (OLS OLI → ETM+: 0,8850, 0,9317, 0,9372, 0,8339,
  0,8639, 0,9165, com interceptos 0,0183...). Além disso são aplicados aos números digitais
  do Collection 2 (`SR_B*` sem a escala 0,0000275 e o offset −0,2), com interceptos em
  reflectância, que ali viram quase nada. Corrigir muda os compostos de quem usa o
  `download_gee_*`, e o FAQ do GEE desaconselha esse ajuste no Collection 2: decisão do
  usuário (tirar o ajuste, ou aplicar os de Roy na escala certa).

### 16b: HLS no `build_time_series`, e `harmonize` vira `bandpass_adjust` — **Feito** (1.3.0)

Pergunta do usuário: "o `zeit.harmonize` gera um dataset igual ao HLS?". Não: faz só a etapa
de bandpass. O HLS também corrige a atmosfera dos dois sensores com o mesmo algoritmo (LaSRC),
mascara nuvens com o mesmo Fmask, normaliza o BRDF (visada no nadir, Sol na latitude do
centro do tile) e põe tudo numa grade de 30 m. O nome prometia mais do que a função faz.

- **Rename:** `zeit.harmonize` → `zeit.bandpass_adjust` (o termo do próprio HLS, "bandpass
  adjustment"), CLI `zeit bandpass-adjust`, atributos `bandpass_adjusted`/`bandpass_bands`.
  **Sem alias**, por decisão do usuário: o nome tinha poucas horas de publicado na 1.1.0. É
  uma exceção consciente à política da 1.0 (aviso por uma minor, remoção só na major).
- **HLS pelo `build_time_series`** (Planetary Computer: `hls2-l30`, `hls2-s30`), conferido com
  o Guia do Usuário v2.0 (Tabelas 3 e 6–9) e com itens reais. Achados antes de mexer:
  - `"hls2-s30"` e `"hls2-l30"` contêm `"s2"`: o zeit tratava os dois como Sentinel-2. A
    máscara pedia a banda `SCL` (que não existe) e era pulada sem aviso; o mapa de bandas dos
    compostos usaria `B08` como NIR e `B11` como SWIR1 no L30, onde `B11` é termal.
  - Os itens não têm `raster:bands`: o cubo saía em números digitais (B04 3709–7116 em
    Libya-4), não em reflectância.
- O que foi feito: o `Fmask` como banda de QA (bits 1 nuvem, 2 adjacente, 3 sombra; 255
  fill; neve, água e aerossol ficam); escala 0,0001 na reflectância, 0,01 no termal do L30 e
  nos ângulos (sem offset); os fills −9999 e 40000 viram NaN. As bandas podem ser pedidas pelo
  papel (`blue` ... `swir2`, `coastal`): cada produto lê o seu asset (NIR: `B05` no L30, `B8A`
  no S30) e a banda fica com o nome do papel. `collection=["hls2-l30", "hls2-s30"]` monta os
  dois e junta numa série ordenada no tempo (`join_in_time`, que o `bandpass_adjust` também
  usa); com os dois, os papéis são obrigatórios (o mesmo nome de asset é outra banda em cada
  um). `apply_cloud_mask=True` numa coleção sem QA conhecida agora avisa que nada foi
  mascarado. `bandpass_adjust` recusa cubos HLS (já ajustados).
- **Medido** (Libya-4, 2022–2023, mesmos critérios dos pares do 16): HLS L30 × S30, 27 pares,
  razão S30/L30 de 0,988 a 1,014 por banda. L2A + Collection 2: 1,05–1,14 antes e
  ~1,05–1,13 depois do `bandpass_adjust`. A doc agora recomenda o HLS primeiro e deixa o
  `bandpass_adjust` para cubos L2A (datas antes do HLS, bandas de 10 m).
- Testes em `tests/test_cube.py` (3 novos): QA, mapa de bandas e bits do Fmask; as escalas
  do HLS por banda e produto; L30 + S30 por papel com fill, nuvem, reflectância, ordem no
  tempo, a recusa de nomes de asset com os dois produtos e a recusa no `bandpass_adjust`.

### 16c: os downloads do GEE sem o ajuste sem fonte — **Feito** (1.4.0)

Decisão do usuário: opção A, tirar o ajuste. `get_harmonized_collection` (e com ele os
`download_gee_*`) passa a juntar Landsat 5/7/8/9 do Collection 2 como vêm, só com a máscara de
nuvem e os nomes das bandas do 5/7 trocados pelos do 8/9. É o que o FAQ do Earth Engine
recomenda para o Collection 2, e é coerente com o `bandpass_adjust`, que também não ajusta
Landsat por padrão. Os compostos dos anos de Landsat 8/9 mudam alguns por cento em relação às
versões até a 1.3 (a nota da versão diz isso). `harmonize_oli_to_etm` fica, com
`DeprecationWarning` (sai na 2.0, como manda a política da 1.0). A opção de aplicar Roy na
escala certa (`etm=`) não foi pedida. Testes em `tests/test_gee_harmonization.py`, com um `ee`
falso que registra as chamadas: nenhuma cena multiplicada ou somada, as bandas do 5/7
renomeadas, o aviso da função antiga.

## Fase 17: comparar embeddings no viewer — **Feito** (1.2.0)

Pedida em 2026-10-10: ver embeddings como no Janus, comparando o pixel sob o mouse com o
resto da imagem. A PCA do `zeit.plot` (15b) mostrava as dimensões como cor, mas não
respondia "onde mais está isto?" nem "o que mudou aqui?" sem uma chamada ao Python por
pergunta.

```python
emb = zeit.load_embeddings("aoi.gpkg", source="alphaearth", years=range(2018, 2025))
zeit.plot(emb)       # vista: componentes, similaridade (ao cursor) ou mudança entre anos
```

**Princípio:** os vetores vão ao navegador, não as cores. Com os vetores na GPU, trocar de
vista, de referência ou de ano não volta ao kernel, e a similaridade segue o mouse.

### O que foi feito (1.2.0)

- **Modo embedding no viewer** (`zeit/_plot/_embeddings.py`, `embeddings.js`): o cubo vai
  ao navegador como vetores int8 (uma escala por dimensão, dos percentis 0,1–99,9 de uma
  amostra; pixel sem embedding marcado com −128 na primeira dimensão), em camadas de 4
  dimensões (`(D/4, h, w, 4)`) que entram direto numa textura `RGBA8I` do WebGL2. Um shader
  só desenha as três vistas; as linhas por dimensão (referência × escala, componentes ×
  escala, escala²) vão numa textura float pequena, não em uniforms.
- **Componentes (RGB):** três das seis primeiras componentes principais (`pca_fit`, que o
  `pca_rgb` passou a usar), com a variância explicada, ajustadas em todos os anos ou na área
  visível (pedido `pca`, reajustado quando o pan/zoom para; usa os anos já enviados).
- **Similaridade:** cosseno de cada pixel com o vetor sob o cursor, ao vivo; clique fixa o
  pino (clicar nele de novo ou Esc solta); "manter o ano da referência" compara os outros
  anos com o do pino. Cores do percentil 2 da similaridade até 1.
- **Mudança:** 1 − cosseno com o ano anterior (ou um ano escolhido), a mesma distância do
  `embedding_change`; cores de 0 ao percentil 98.
- Painel ao lado do mapa com a vista, as opções e o perfil latente (os D valores do cursor e
  do pino); o gráfico embaixo segue o cursor: a similaridade do pixel (e do pino) com a
  referência em cada ano, pelo `drawChart` do viewer, sem pedido ao kernel.
- Até 48 MB por ano no navegador (células maiores acima disso); o zoom busca a janela em
  células mais finas, com o segundo ano junto na vista de mudança.
- Medido (Edge headless, janela local): cubo sintético 500 × 500 × 128, 4 anos: primeiro ano
  na tela em 1,2 s, os quatro em 3,7 s, similaridade redesenhada ~30 ms depois de mover o
  mouse. Conferido também em AlphaEarth real (Rondônia, 7 anos × 64 dimensões, 554 × 549):
  com o cursor numa floresta, as pastagens ficam em ~0,4 e as outras florestas perto de 1.
- Testes em `tests/test_plot_embeddings.py` (9), um deles no Edge headless: a similaridade e
  a mudança lidas de volta do shader (em 16 bits) conferem com o cosseno do numpy (< 5e-3).
- Bug achado no caminho: um nome declarado em dois arquivos do bundle (`pct`, também no
  `interpret.js`) quebrava o módulo inteiro do `zeit.interpret`; um teste confere os nomes
  sem navegador.

**Diferenças em relação ao Janus:** sem ROI desenhada (a "área visível" faz o papel da PCA
local, e o pan/zoom é o jeito de escolher a área no viewer) e sem a vista de uma dimensão
como banda (`zeit.plot(emb, band="A07")` já faz isso).

## Fase 18: muitos tiles em vários computadores da rede — **Feito** (1.6.0)

Pedida em 2026-10-14, a partir do que foi feito no Terraflux. Hoje o paralelismo entre
máquinas passa pelo Dask (`dask scheduler`, `dask worker`, regra no firewall, versões
alinhadas, variáveis do OpenMP no macOS), e a seção de Troubleshooting do tutorial
`parallel-cloud-processing.md` mostra quanta coisa dá errado para quem nunca montou um
cluster. O caso que motiva: uma pasta com muitos tiles Landsat para o LandTrendr,
processada no PC principal e em outros computadores da mesma rede, ou só nos outros,
com o principal livre para outras coisas.

```bash
# em cada computador ajudante, um comando só
zeit worker                      # espera tiles; na primeira vez pede o código do grupo
zeit worker --cores 6            # empresta só parte da máquina

# no computador principal
zeit landtrendr tiles/ out/ --helpers                   # processa aqui e nos ajudantes
zeit landtrendr tiles/ out/ --helpers --no-local        # só orquestra; a CPU fica livre
zeit landtrendr tiles/ out/ --helpers --local-cores 4   # ajuda com parte dos núcleos
```

```python
zeit.run_tiles("landtrendr", "tiles/", "out/", helpers=True, local=False, max_segments=6)
```

**Princípio:** a unidade de trabalho é o tile inteiro, não o chunk do Dask, e o ajudante
só executa comandos do zeit (os mesmos do CLI, com os parâmetros), nunca código arbitrário.
O usuário não vê "scheduler", "porta" nem "worker": vê "ajudar" e "usar ajudantes". Com
`--no-local` o principal só serve os tiles e grava os resultados, mas precisa continuar
ligado; desligado ou suspenso, o lote pausa e retoma depois.

### Por que não o Dask

- Por blocos, o Dask manda arrays decodificados (no máximo com lz4) a partir da máquina que
  tem os arquivos, e não sabe que o cabo dela é o gargalo nem que o tile processado ali não
  precisa viajar. E hoje o `load_raster` abre o caminho em cada worker: um ajudante sem os
  arquivos falha.
- Uma tarefa do Dask por tile funcionaria, mas agendar de 50 a 500 tarefas independentes é
  trivial; a transferência dos arquivos, a pré-busca e a retomada teriam de ser feitas de
  qualquer jeito.
- Um worker do Dask executa qualquer pickle que recebe: emprestar a máquina seria dar
  execução de código a quem controla o scheduler.
- Avaliados e descartados também: pasta compartilhada (SMB: os mesmos bytes sem compressão,
  o GDAL lendo aos pedaços pela rede, permissões do Windows), HTCondor (feito para usar
  desktops ociosos, mas a instalação é a complexidade que se quer evitar), Ray, Celery e RQ
  (o perfil do Dask, alguns com um Redis).

O Dask continua sendo o caminho para um cubo único maior que uma máquina (ver Para depois).

### O que limita: a rede, não a CPU

Do `docs/benchmarks/performance.md`: um tile de 54,7 M px × 41 anos roda o LandTrendr em
98 s (i5-13600K, 20 threads). Enviar esse tile por 1 Gbps (~110 MB/s):

| Tile | Tamanho | Envio | Ajudantes que o cabo do principal sustenta* |
|---|---|---|---|
| float32 sem compressão | 9,0 GB | ~80 s | ~1 |
| float32 + ZSTD sem perda (como o zeit envia) | ~6,3 GB (medido: 1,43×) | ~57 s | ~1,7 |
| int16 sem compressão | 4,5 GB | ~40 s | ~2,5 |
| int16 + ZSTD com predictor | ~2,9 GB (medido: 3,1×) | ~26 s | ~4 |
| o mesmo por Wi-Fi | ~2,9 GB | ~60–100 s | ~1–2 |

\* Do porte da máquina do benchmark (tempo de processar ÷ tempo de enviar); ajudantes mais
fracos demoram mais por tile e cabem mais deles.

- O formato do tile pesa mais que a tecnologia de transporte. int16 × 10000 perde precisão
  (4 casas no NBR): é opção explícita, nunca automática. Sem perda, float32 com ZSTD e
  predictor 3 ganha menos (medido: 1,43× no NBR do tile 215/067; int16 com ZSTD: 3,1×).
- Expectativa: 100 tiles levam ~2,7 h no principal sozinho; com 3–5 ajudantes no cabo e
  tiles int16 comprimidos, algo entre 30 e 50 min. Por Wi-Fi o ganho é pequeno.

### Baixar nos ajudantes: só com links independentes

Quando os tiles vêm do STAC ou do GEE, a tarefa pode ser "baixe e processe o tile X", sem
nada passar pelo principal. Mas só acelera com links de internet independentes (outro
prédio, a casa de um colega, VMs perto dos dados):

- STAC: montar um tile do zero leva ~35 min e ~41 GB, contra 98 s de LandTrendr, e o
  benchmark já está no limite do link (20–22 MB/s de 22–26). Ajudantes no mesmo laboratório
  dividem esse link.
- GEE: o limite de requisições simultâneas é do projeto (~2 no Restricted Mode, ~40 no
  padrão), não da máquina; ajudantes com a mesma conta dividem a cota.

O worker mede o próprio download e o principal avisa quando os links são o mesmo.

### De onde vêm os tiles: disco do principal ou NAS

- **Disco do principal:** o caso base; o principal envia. Num HD (não SSD) o disco pode virar
  o gargalo antes da rede (~150–200 MB/s lendo em sequência, bem menos com leituras
  concorrentes): o principal lê um tile por vez, em sequência, para todos os destinos (o
  benchmark de leitura do tutorial já mostrou 16 threads 4,6× mais lentas que 1 num NVMe).
- **NAS que todas as máquinas veem:** o ajudante lê direto do NAS, sem passar pelo principal
  (passar por ele dobraria o tráfego no cabo dele). A tarefa leva o caminho; o ajudante
  confere que enxerga o mesmo arquivo (tamanho e data, ou hash de um trecho) e, se não
  enxerga, o principal envia como no caso base. Caminhos diferentes entre máquinas (`Z:\`,
  `\\nas\tiles`, `/mnt/nas`) com um mapa no worker (`zeit worker --map Z:\=/mnt/nas`), e UNC
  por padrão no Windows.
- No NAS o ajudante copia o tile inteiro para um temporário local, em sequência, em vez de o
  GDAL ler aos pedaços pela rede (o problema da pasta compartilhada como transporte).
- O gargalo passa a ser o NAS (muitos têm 1 GbE e discos HDD em RAID): a mesma tabela vale
  com o link do NAS no lugar do cabo do principal, e o principal com `--no-local` deixa de
  carregar dados. Com 10 GbE ou agregação de links cabem bem mais ajudantes.
- Resultados: gravados direto na pasta de saída quando o ajudante a enxerga (rename atômico
  no mesmo compartilhamento), senão enviados ao principal; são pequenos perto da entrada.

### A fila

- **Puxada:** cada ajudante pede o próximo tile quando fica livre; isso equilibra máquinas
  rápidas e lentas. Os tiles maiores saem primeiro.
- **Pré-busca:** o próximo tile chega enquanto o atual é processado.
- **Local primeiro:** o principal (sem `--no-local`) pega tiles sem custo de rede; um
  ajudante só recebe um tile se terminaria antes de o principal chegar nele.
- **Fim da fila duplicado:** os últimos tiles atrasados rodam também em máquinas ociosas, e
  vale o que terminar primeiro (as *backup tasks* do MapReduce), para não esperar o ajudante
  mais lento.
- **Comprimido nos dois sentidos:** o arquivo vai como está no disco, ou recomprimido por
  bloco no envio (ZSTD rápido) quando não tem compressão; os resultados voltam comprimidos.
- **Cache por hash no ajudante:** rodar de novo com outros parâmetros não reenvia os tiles.
- **Retomada:** cada resultado é gravado com rename atômico; rodar de novo pula os tiles
  prontos ("180 de 200 prontos"), e o tile de um ajudante que cai volta para a fila.
- **Medições e avisos:** velocidade da rede, tempo por tile, estimativa do total e "a rede é
  o gargalo; mais ajudantes não vão acelerar"; aviso ao mandar float32 sem compressão.

### Descoberta, pareamento e segurança

- **Descoberta:** broadcast UDP na rede local (só a biblioteca padrão; zeroconf não precisa).
- **Pareamento:** o código curto (`ZT-4821` ou QR) é só o convite: autentica um pareamento
  único, que expira em minutos e tem limite de tentativas. Nele o ajudante recebe o segredo
  do grupo (aleatório, 256 bits) e fixa o certificado TLS. O grupo fica salvo nos dois lados;
  depois basta `zeit worker`.
- **Versão rígida:** zeit, Python e plataforma conferidos antes de entrar, com mensagem
  clara ("este computador tem o zeit 1.3.0; atualize para 1.4.0").
- **Portas fixas** (faixa curta) e `zeit worker --firewall`, que cria a regra do Windows só
  para a sub-rede, com elevação.
- **O que o Troubleshooting pede à mão, o worker faz sozinho:** roda com o `sys.executable`
  dele (nada de outro Python no PATH), define `KMP_DUPLICATE_LIB_OK`/`OMP_NUM_THREADS` no
  macOS, passa os núcleos emprestados como `n_jobs` e impede a suspensão da máquina enquanto
  há tarefa (`SetThreadExecutionState`, `caffeinate`, `systemd-inhibit`).

### Etapas

- **18a:** fila, `zeit worker`, `--helpers`/`--no-local`/`--local-cores`, `zeit.run_tiles`,
  descoberta, pareamento, checagem de versão, retomada e medições. Sem dependência nova além
  da `cryptography` para o TLS. — **Feito** (1.6.0; a 1.5.0 ficou só no git, sem publicar)
- **18b:** formato compacto como padrão sugerido: int16 com ZSTD e predictor no
  `save_raster` e nos downloads, e a recompressão no envio. — **Feito** (1.6.0)
- **18c:** ajudantes que baixam os próprios dados (STAC, GEE), para links independentes.
  — **Feito** (1.6.0)

### 18a: o que foi feito

- **`zeit/_tiles/`**, em módulos: `_group` (segredo do grupo, código do convite, provas,
  versão), `_net` (HTTP sobre TLS, handshake, broadcasts UDP), `_tasks` (comandos, opções,
  plano, execução de um tile, tar), `_coordinator` (fila e servidor), `_worker` (o ajudante),
  `_pairing` (convite e entrada no grupo), `_system` (não suspender, firewall). Na API:
  `zeit.run_tiles`, `zeit.run_worker`, `zeit.invite_helpers`. No CLI: `--tiles`, `--helpers`,
  `--no-local`, `--local-cores` e `--port` nos 15 comandos que leem um raster; `zeit worker`;
  `zeit helpers invite|list|firewall|leave`. `cli.main` virou `build_parser()` + `main(argv)`.
- **Um tile = um processo** `python -m zeit.cli <comando> <tile> <saída> <opções> --jobs <núcleos>`,
  aqui ou no ajudante: um crash custa um tile, e o ajudante confere as opções com o próprio
  parser antes de rodar (nada de `--tiles`/`--helpers`, nada de caminhos de arquivo; os
  arquivos de todos os tiles, como `--patterns`, vão à parte e o ajudante põe o caminho local).
- **Rede:** HTTP/1.1 sobre TLS com `http.server`/`http.client` da biblioteca padrão, certificado
  autoassinado por execução (`cryptography`). As provas HMAC (as duas pontas) incluem a
  impressão digital do certificado, e o ajudante a fixa nas conexões seguintes: sem homem no
  meio, sem CA. Medido: 1 GB em 2,05 s (488 MB/s) no loopback, folga de 4× sobre 1 GbE.
- **Descoberta:** quem faz broadcast é o ajudante ocioso (UDP 47800); o coordenador responde
  com a porta TCP (47801). Só o coordenador escuta, então só ele precisa da regra de firewall
  (`zeit helpers firewall`: `netsh`, `remoteip=localsubnet`, um pedido de elevação). `--connect`
  quando o broadcast não chega (outra sub-rede, VPN).
- **Pareamento:** código de 8 caracteres Crockford base32 (40 bits), chave por scrypt
  (n=2^15, sal por convite), 10 códigos errados fecham o convite. O ajudante recebe o segredo
  de 256 bits, guardado em `%APPDATA%\zeit\group.json` (ou `~/.config/zeit`).
- **Versão:** além do número, uma impressão digital do código Python do zeit. Achado no teste:
  neste ambiente de desenvolvimento os metadados instalados diziam 0.24.0 num processo e
  0.43.0 noutro (egg-info velho na raiz); a versão agora vem do `pyproject.toml` quando o zeit
  roda de um checkout.
- **Fila:** puxada; o ajudante segura até dois tiles (um rodando, um chegando); maiores
  primeiro; o último tile fica no principal quando ele terminaria antes; um tile atrasado vai
  também a uma máquina ociosa que terminaria antes com folga (30 s ou 10%), e o primeiro
  resultado vale (o outro é cancelado pelo heartbeat). Estimativas por máquina: bytes/s de
  processamento e de busca (média móvel). Falha: tenta em outra máquina; duas falhas, desiste.
  Uma transferência que quebra (tile ou resultado) não é falha do tile: ele volta à fila (até
  5 vezes, depois conta como falha).
  Heartbeat a cada 5 s; 60 s sem notícia, a máquina sai e os tiles voltam à fila; uma tentativa
  que o ajudante não relata em 20 s (resposta perdida) também volta.
- **Disco e NAS:** o principal lê os tiles em pedaços de 16 MB, um por vez. O ajudante usa o
  arquivo do NAS quando tamanho e SHA-256 do primeiro e do último MiB conferem (drive mapeado
  do Windows vai como UNC; `--map SRC=DST` para Linux/macOS) e copia o tile inteiro para o
  cache. Cache LRU de 20 GB, com a data de modificação na chave.
- **Retomada:** cada tile termina com `os.replace` da pasta pronta e um `.zeit-tile.json` com o
  hash das opções (e dos arquivos compartilhados); rodar de novo pula os prontos; outras opções
  na mesma pasta de saída dão erro em vez de misturar.
- **Avisos:** float32 sem compressão; rede como gargalo (ajudantes esperando tiles mais de 25%
  do tempo, sem contar o primeiro tile de cada um); nenhum ajudante depois de 20 s, com o que
  fazer.
- **Diferente do plano:** "local primeiro" vale só para o último tile. (Na 18a os resultados
  sempre voltavam pelo principal; depois passaram a ir direto ao NAS, ver abaixo.)
- Testes em `tests/test_tiles.py` (18): opções, arquivos compartilhados, opções recebidas
  recusadas, mapa de caminhos, tar que tenta sair da pasta, execução local e retomada, tile
  quebrado, o CLI, um ajudante pela rede e pelo "NAS", o cache, grupo/versão/código errados,
  pareamento, a descoberta por UDP, a duplicação de atrasados, transferências quebradas e o
  último tile que fica no principal. Ponta a ponta também com um
  `zeit worker` de verdade em outro processo.

### 18b, 18c e os resultados no NAS: o que foi feito

- **Resultados direto no NAS:** o coordenador grava em `<saída>/.zeit-partial/` um arquivo de
  prova com um token aleatório e manda o caminho (UNC, se for drive mapeado) com a tarefa. O
  ajudante que lê o mesmo token ali (pelo `--map` também) copia as saídas para
  `.zeit-partial/<tile>-<tentativa>-placed/` e só avisa; o coordenador confere (só arquivos
  comuns, sem links, sem marcador) e faz o `os.replace` como antes. Se a cópia falha, envia
  pela rede. Ajudante que não vê a pasta: nada muda.
- **18b, compressão no envio:** um tile guardado sem compressão vai para a rede como uma
  cópia ZSTD sem perda (nível 1, predictor do tipo, todas as bandas, descrições, tags e
  NoData; DEFLATE onde o GDAL não tiver ZSTD), feita uma vez por tile em
  `.zeit-partial/send/` e apagada quando o tile termina. `compress_transfers=False` desliga.
  Medido no tile 215/067 (8 anos de NBR float32, 1,89 GB): 1,43× menor, a 308 MB/s com 2
  threads (575 MB/s com 4), três vezes o que um cabo de 1 Gbps carrega. O mesmo NBR em int16 ×
  10000 com ZSTD: 3,1× menor que o float32 (a tabela acima, que estimava 3,6–6×, foi corrigida
  com isso).
- **18b, formato compacto:** o `save_raster` já grava DEFLATE com predictor e o downloader do
  GEE LZW com predictor; trocar o padrão para ZSTD quebraria a leitura em GIS antigos, então
  ficou como está. O int16 entrou como padrão onde o zeit monta tiles para outra máquina (as
  receitas abaixo), e o aviso de float32 sem compressão dá os números medidos.
- **18c, tiles que cada computador baixa ou monta:** `zeit.tile_urls` (https, ou s3/gs/az pelo
  GDAL), `zeit.stac_tiles` (`build_annual_composites` numa caixa por tile, opcionalmente um
  índice) e `zeit.gee_tiles` (`download_gee_timeseries` anual, empilhado num arquivo). São
  receitas em JSON, conferidas por quem as monta contra uma lista fechada de tipos e opções
  (URL só com esquema de rede: uma receita nunca nomeia um arquivo do ajudante). Quem processa
  o tile o monta num processo à parte (`python -m zeit._tiles._sources`) no próprio cache,
  com a chave = hash da receita e da versão do zeit; a principal também, quando processa. O
  índice sai em int16 × 10000 (NoData −32768) por padrão. Tamanhos desconhecidos antes de
  montar: todos pesam 1 na fila, e o tempo de montar entra na estimativa de cada máquina. A
  retomada confere também a receita (outra fonte com o mesmo nome dá erro em vez de misturar).
  No CLI, um `.txt` de URLs como entrada; STAC e GEE só pela API.
- **Aviso de link compartilhado:** com receitas, um ajudante na mesma /24 da principal gera o
  aviso de que provavelmente divide o link de internet (e a cota do Earth Engine é por projeto).
- Testes (23 no total em `tests/test_tiles.py`): tile sem compressão vai comprimido e dá o
  mesmo resultado; URLs servidas por um servidor HTTP local, aqui e num ajudante, com retomada
  e conflito de fonte; tile que não monta; receitas recusadas; o int16 compacto; resultados
  colocados direto na pasta (no teste "pelo NAS"). STAC e GEE de verdade não entram nos testes
  (rede e credenciais): só as receitas.

## Fase 19: os modelos de `zeit.ai` contra os originais, e dois pré-treinados — **Feito** (1.7.0)

Pedida em 2026-10-17: o Siamese era o único modelo com cara de errado (mais lento que o
"original" e comparado só a um análogo, o DTW do `sits`). Depois, das tendências de deep
learning em séries de satélite, ficou o que tem código e pesos abertos para validar como o
resto do zeit, roda em CPU e no Windows e resolve algo novo: o Presto agora, o Prithvi-EO-2.0
no lugar do wrapper do `transformers`. Mamba (kernels só CUDA/Linux, e o L-TAE já é linear no
tempo), Clay, DOFA, AnySat e difusão (pixels gerados que viram quebras falsas) ficaram de fora.

### O que foi feito

- **Siamese = FC-Siam-diff** (Daudt et al. 2018), escrito do artigo; o código dos autores não
  tem licença, então roda só no harness. Mesmos pesos, mesma saída (5,6e-16 em float64, tamanhos
  ímpares inclusive); as convoluções transpostas de passo 1 do decoder viraram convoluções com o
  kernel invertido. As duas datas passam juntas pelo encoder: na predição dá o mesmo, no treino o
  batch norm vê as duas datas juntas, e treina igual (F1 0,979 contra 0,971 em cinco sementes; a
  hipótese de que o BN por data ajudava não se confirmou em seis sementes determinísticas). A
  rede antiga (uma redução, sem skip connections, 64 canais na resolução cheia) era 2-3,4× mais
  lenta que a dos autores e teve uma semente com F1 0,64. Janela de 16 ou mais (não "par").
- **`zeit.ai.Presto`** e **`zeit.ai.presto_embeddings`** (Tseng et al. 2023, MIT): encoder portado
  com os nomes dos pesos dos autores; lê as bandas do cubo nas unidades dele (refletância 0-1 ou
  0-10000, dB ou linear, detectados das amostras), NaN onde falta, e normaliza como o Presto.
  Encodings iguais aos dos autores até 1,2e-6 (zero em 3 de 5 casos). `presto_embeddings` dá um
  cubo de embeddings como o do TESSERA (`embedding_source="presto"`; um encoder ajustado é outro
  espaço, com o hash dos pesos), cada pixel com a própria lat/lon.
- **`zeit.ai.Prithvi`** (Prithvi-EO-2.0, Apache-2.0): as seis variantes publicadas, encoder portado
  do `prithvi_mae.py` sem `transformers` nem `timm`; tokens iguais aos dos autores até 7,9e-7 do
  maior valor em todas, com e sem datas e lugar, 1-4 datas, janelas de 112 (posições
  interpoladas). O decoder até a classe por pixel é do zeit, e precisou de um ramo na resolução
  do pixel: só dos tokens de 16 × 16, a borda de um lago ficava presa à grade e dependia da
  posição na janela (67-84% num teste fácil; com o ramo, 100%). `GeoFoundationViT` virou um
  alias com aviso; o antigo caía calado numa convolução sem treino quando o código remoto do
  Prithvi-100M quebrava, o que já acontecia sempre.
- **Pipeline:** `_Spec.raw` para os modelos que normalizam sozinhos (as amostras vão com NaN);
  `samples` guarda a lat/lon do centro das amostras; `build` recebe os argumentos do usuário
  (o `band_map` vale na detecção das unidades); `load` não baixa pesos de novo.
- **Pesos** (`zeit/ai/_weights.py`): revisão fixa de onde os autores publicam, SHA-256 conferido
  uma vez, cache em `~/.cache/zeit/weights`, `ZEIT_WEIGHTS` com uma pasta de cópias para usar
  offline.
- **Dependências:** saíram `transformers` e `einops` (nenhum era mais importado).
- **Harness** (`cdts_vs_originals/scripts/compare_siamese_daudt.py`, `compare_presto.py`,
  `compare_prithvi.py`): o código oficial de cada um rodando lado a lado, com stubs do Earth
  Engine para o pacote do Presto.

## Fase 20: HPC e Slurm sem configuração — **Feito** (2.3.0)

Pedida em 2026-10-23. Hoje o zeit roda num nó de cluster, mas quem usa precisa saber
coisas que a biblioteca deveria resolver sozinha: passar `--jobs $SLURM_CPUS_PER_TASK`
em todo comando, desconfiar do `OMP_NUM_THREADS` que o módulo do cluster exporta, apontar
caches para o scratch, baixar pesos no nó de login e montar à mão o job array que divide
os tiles. A meta é que o usuário de HPC escreva o mesmo comando que escreveria no desktop,
e o zeit perceba onde está:

```bash
#!/bin/bash
#SBATCH --cpus-per-task=16 --mem=32G --time=02:00:00
#SBATCH --array=0-49
zeit landtrendr tiles/ out/ --tiles      # cada tarefa do array pega a sua parte dos tiles
```

```bash
zeit slurm landtrendr tiles/ out/ --cpus 16 --mem 32G --time 2:00:00   # escreve (e com --submit, envia) o script acima
zeit tiles status out/                                                 # feitos, falhos, faltando, e o --array para reenviar
zeit doctor                                                            # threads, de onde vieram, caches, rede, versão
```

**Princípio:** nada de variável de ambiente nova obrigatória. Num job (Slurm, PBS, LSF),
os padrões mudam sozinhos para o que faz sentido num nó alocado (todos os núcleos do job,
nenhum reservado), e quem quiser outra coisa continua passando `n_jobs`/`--jobs`. O que
não dá para adivinhar (nó sem internet, credencial do GEE) vira uma mensagem que diz o que
fazer, em vez de um travamento ou um timeout.

### O que se achou no código (2.0.0)

- **`n_jobs=-1` conta o nó inteiro, não o job.** O core em Rust faz certo: `max_threads()`
  em `rust/zeit-core/src/parallel.rs` lê `OMP_NUM_THREADS` e, sem ele,
  `available_parallelism()`, que no Linux respeita o cpuset e a cota do cgroup que o Slurm
  aplica. Mas a camada Python resolve o `-1` antes, com `os.cpu_count()` (todos os núcleos
  da máquina), e passa um número explícito ao Rust: `_lt.py` (`_segment_block`),
  `_ccdc_api.py` (`_threads`), `_series_api.py` (`_jobs`), `_twdtw_api.py`, `_warp.py`
  (`resolve_threads`), `raster.py` (duas vezes), `_tiles/_worker.py` (`default_cores`) e
  `_tiles/_coordinator.py`. Num nó de 128 núcleos com `--cpus-per-task=8`, são 127 threads
  presas em 8 CPUs; SOM e SNIC, com barreiras entre as fases, são os que mais sofrem.
- **O README promete o que a camada Python não cumpre:** "When `OMP_NUM_THREADS` is set, it
  takes the place of the core count". Só vale para as funções que passam `-1` direto ao Rust;
  nas listadas acima o `os.cpu_count()` ganha.
- **Inconsistência:** `_landtrendr.py` (`run_landtrendr_batch`) usa todos os núcleos com
  `n_jobs <= 0`; o resto usa todos menos um.
- **"Todos menos um"** é bom no desktop e desperdiça um núcleo pago num job (8 → 7).
- **`OMP_NUM_THREADS=1` exportado pelo cluster** (comum nos módulos, para proteger o MPI)
  deixa o Rust com uma thread, sem aviso.
- **Dask com threads aninhadas:** cada bloco do `map_blocks` recebe o mesmo `n_jobs`; com o
  scheduler de threads do Dask (que conta os núcleos certo, pelo cgroup), são N blocos × N
  threads. Acontece no desktop também, mas pesa mais em nós grandes.
- **`run_tiles` com várias tarefas na mesma pasta de saída:** `clean_partial` apaga
  `<saída>/.zeit-partial` inteiro no fim do lote, inclusive o tile que outra tarefa do array
  ainda está escrevendo lá. O `finalize` (checa `target.exists()` e faz `os.replace`) já é
  seguro para tiles diferentes; o problema é só a pasta parcial compartilhada.
- **`--helpers` num cluster:** a descoberta é broadcast UDP (47800) e TCP (47801), feita
  para rede local; entre nós de computação o broadcast em geral não passa, e o coordenador
  fica esperando ajudantes que nunca aparecem.
- **Caches no `$HOME`** (cota pequena, às vezes só leitura nos nós): pesos
  (`ai/_weights.py`) e embeddings (`_embeddings.py`, `_default_cache`) usam
  `Path.home() / ".cache"` fixo; os tiles do `zeit.plot` (`_plot/_overlay.py`) também. Só o
  cache dos tiles da Fase 18 respeita `XDG_CACHE_HOME`.
- **Nós sem internet:** STAC, GEE, embeddings e pesos falham com o erro da biblioteca de
  rede, sem dizer que o nó é isolado. Para os pesos já existe `ZEIT_WEIGHTS`.
- **GEE num job:** `initialize_gee` chama `ee.Authenticate()` quando o `Initialize` falha,
  o que num job sem terminal trava ou cai. Não há caminho por conta de serviço.
- **Instalação:** o cibuildwheel 4 gera manylinux_2_28 só para x86_64; clusters com glibc
  antiga (CentOS 7, 2.17) e ARM (Grace, aarch64) compilam do código e precisam do Rust.
  O `torch` é dependência obrigatória: gigabytes no venv para quem só usa LandTrendr. Não
  há imagem publicada para o Apptainer, só o `Dockerfile`.

### 20a: threads certas em qualquer máquina

- **Uma fonte só:** o Rust expõe `_core.parallel.available_threads()` (o mesmo
  `max_threads()` de hoje, com as regras abaixo), e a camada Python inteira usa um helper,
  `zeit._threads.resolve(n_jobs)`, no lugar dos oito `os.cpu_count()`. Ou, onde o número só
  vai para o Rust, passar o `-1` adiante e deixar `parallel::threads` decidir.
- **Ordem de quem manda:** `n_jobs > 0` explícito > `ZEIT_NUM_THREADS` > `OMP_NUM_THREADS` >
  `SLURM_CPUS_PER_TASK` (só se o affinity mostrar mais CPUs que ele, isto é, cluster sem
  cgroup) > affinity/cgroup (`available_parallelism`). Os tiles passam a definir
  `ZEIT_NUM_THREADS` nos subprocessos, e não `OMP_NUM_THREADS`, para não brigar com o que o
  cluster exporta.
- **Reservar um núcleo só fora de job:** dentro de um job (`SLURM_JOB_ID`, `PBS_JOBID`,
  `LSB_JOBID`) ou com o affinity menor que a máquina, `-1` usa todos. No desktop continua
  todos menos um.
- **Aviso uma vez:** com `OMP_NUM_THREADS=1` (ou `ZEIT_NUM_THREADS` menor que o affinity)
  dentro de um job com mais CPUs, um `warnings.warn` dizendo de onde veio o 1 e como mudar.
- **`_landtrendr.py`** passa a seguir a mesma regra que o resto.
- **`zeit doctor`:** imprime threads e a origem do número (`affinity 16 de 128; Slurm job
  123456`), os caches e se são graváveis, se há rede (STAC, Earth Engine, Hugging Face),
  versão do zeit, do Python e da plataforma. É o primeiro comando do tutorial de HPC e o
  que se pede num issue.
- **Testes:** env vars com `monkeypatch`; no Linux do CI, `os.sched_setaffinity(0, {0, 1})`
  num subprocesso e conferir que `resolve(-1)` dá 2 (fora de job) e que o Rust concorda;
  `SLURM_JOB_ID` simulado muda a reserva.
- **Docs:** o parágrafo "Multi-core CPU Scaling" do README e as tabelas de `n_jobs` da API.

### 20b: Dask sem threads aninhadas

- Dentro de um bloco, `n_jobs=-1` vira `max(1, threads_disponíveis // blocos_simultâneos)`:
  no scheduler de threads, `blocos_simultâneos` é o `num_workers` do Dask; num worker do
  `distributed`, o `nthreads` dele (`distributed.get_worker()`). Com `n_jobs` explícito,
  nada muda.
- **Medir antes de decidir:** LandTrendr e CCDC num cubo em chunks, 16 e 64 núcleos, com
  e sem a divisão. Se a diferença for pequena (os blocos já saturam o nó), basta documentar.
- Fecha o "`n_jobs` automático dentro de um worker" que estava em Para depois.

### 20c: muitos tiles em vários nós, por job array

- **O mesmo comando, a sua parte:** `--tiles` dentro de um job array lê
  `SLURM_ARRAY_TASK_ID`/`SLURM_ARRAY_TASK_MIN`/`SLURM_ARRAY_TASK_MAX`/`SLURM_ARRAY_TASK_STEP`
  (e `PBS_ARRAY_INDEX`, `LSB_JOBINDEX`, que custam uma linha cada) e processa só os seus
  tiles. Divisão estática: a lista ordenada, o tile `i` vai para a tarefa `i mod n`. Não
  depende de lock no sistema de arquivos (NFS e Lustre se comportam diferente com
  `O_EXCL`), e os tiles costumam ter tamanhos parecidos.
- **`--shard i/n`** explícito, para outros gerenciadores ou para dividir à mão; com ele, as
  variáveis do array são ignoradas.
- **Pasta parcial por tarefa:** `<saída>/.zeit-partial/<job>_<tarefa>` (ou
  `<host>-<pid>` fora de job), e `clean_partial` apaga só a sua. Corrige o problema achado
  acima, que vale também para dois `run_tiles` na mesma pasta fora do cluster.
- **Retomada e `--requeue`:** a retomada da Fase 18 já pula os tiles feitos. Falta tratar o
  `SIGTERM` que o Slurm manda antes do limite de tempo (`--signal=B:TERM@120`): parar o
  tile em andamento, limpar a pasta parcial e sair com um código que o `--requeue` reconhece.
- **`zeit tiles status out/`:** junta os marcadores (`MARKER`) e os logs das tarefas:
  feitos, falhos (com o erro), faltando, e a linha `--array=3,17,41` para reenviar só os
  que faltam.
- **`zeit slurm <comando> <entrada> <saída> --cpus --mem --time [--partition] [--submit]`:**
  conta os tiles (`make_plan`), escolhe o tamanho do array, escreve o `sbatch` com `--jobs`
  certo, `--signal`, `--requeue` e o log por tarefa, e o imprime; com `--submit`, chama o
  `sbatch`. A memória sugerida sai do tamanho do maior tile e do comando (a medir com o
  LandTrendr e o CCDC, os dois que mais pedem), e pode ser trocada.
- **`--helpers` dentro de um job:** erro imediato e claro ("os ajudantes são para a rede
  local; num cluster use um job array, veja `zeit slurm`"), em vez de esperar broadcasts.
- **Testes:** variáveis do array simuladas, dois processos na mesma pasta de saída (um
  termina antes e não apaga o parcial do outro), `--shard`, `SIGTERM` no meio de um tile, o
  script do `zeit slurm` comparado com um esperado. Sem Slurm de verdade no CI.

### 20d: caches fora do `$HOME` e nós sem internet

- **Uma raiz para todos os caches:** `ZEIT_CACHE_DIR` > `XDG_CACHE_HOME/zeit` >
  `~/.cache/zeit` (no Windows, `LOCALAPPDATA`, como os tiles já fazem), com as subpastas de
  hoje (`weights`, `embeddings`, `tiles`). Pesos, embeddings, tiles do `zeit.plot` e tiles
  da Fase 18 passam a usar a mesma função. `ZEIT_WEIGHTS` e `cache_dir=` continuam valendo.
- **`zeit fetch`:** baixa no nó de login o que o nó de computação vai precisar:
  `zeit fetch weights presto prithvi-300m`, `zeit fetch embeddings --bbox ... --years ...`
  (o que o `zeit embeddings` já faz, sem processar). Os tiles por receita (`stac_tiles`,
  `gee_tiles`) já podem ser montados antes com o `python -m zeit._tiles._sources`; vale um
  `zeit fetch tiles` em cima dele.
- **Mensagem de nó isolado:** quando a conexão falha com erro de rede (DNS, conexão
  recusada, timeout), e não de HTTP, o erro diz "este computador parece não ter acesso à
  internet (comum nos nós de computação de um cluster); baixe antes com `zeit fetch ...`
  no nó de login".
- **GEE sem terminal:** `initialize_gee` só chama `ee.Authenticate()` com `sys.stdin.isatty()`;
  sem terminal, erro que explica como autenticar no nó de login (as credenciais ficam no
  `$HOME`, que os nós costumam ver) ou usar uma conta de serviço
  (`GOOGLE_APPLICATION_CREDENTIALS` / `ee.ServiceAccountCredentials`, que passa a ser
  aceita).

### 20e: instalação num cluster

- **`torch` opcional:** vai para um extra `ai` (`pip install zeit-cdts[ai]`); `import zeit.ai`
  sem ele dá uma mensagem com o comando. Fora de `zeit/ai/` nada importa o torch (conferido
  em 2.0.0). É uma quebra para quem usa `zeit.ai` só com `pip install zeit-cdts`: entra numa
  minor com nota no README e no changelog, e o `Dockerfile` instala com o extra.
- **Wheels para ARM:** `ubuntu-24.04-arm` na matriz do `build_wheels.yml` (aarch64 nativo,
  sem QEMU), e conferir que numpy, rasterio e o resto têm wheels aarch64.
- **glibc antiga:** um wheel manylinux2014 do zeit só adianta se as dependências também
  instalarem em glibc 2.17 (rasterio e, se continuar obrigatório, o torch, que é
  manylinux_2_28 desde a 2.6). Conferir antes; se não, só documentar a compilação com
  `rustup` (sem root) e o Apptainer.
- **Imagem para o Apptainer:** publicar a imagem do `Dockerfile.cpu` (e a de GPU) no GHCR a
  cada tag, para `apptainer pull docker://ghcr.io/sacridini/zeit-cdts:2.1.0` e
  `apptainer exec --nv zeit.sif zeit landtrendr ...`.
- **conda-forge** fica para depois: muitos clusters usam mamba, mas o pacote em pip com
  wheels resolve o caso comum.

### 20f: tutorial de HPC

`docs/tutorials/hpc-slurm.md`, com o que as etapas acima deixam simples:

- Instalar: venv com pip, ou Apptainer; onde pôr o cache (`ZEIT_CACHE_DIR` no scratch).
- Um nó: `sbatch` com um cubo ou uma pasta de tiles, sem `--jobs` (`zeit doctor` mostra o
  que foi detectado).
- Vários nós: `zeit slurm`, `zeit tiles status`, reenvio, `--requeue`.
- Nó sem internet: `zeit fetch` no nó de login.
- GPU para o `zeit.ai`: `--gres=gpu:1` e `--nv` no Apptainer.
- Troubleshooting: `OMP_NUM_THREADS=1` do módulo, cota do `$HOME`, glibc antiga, GEE sem
  terminal.
- Um cubo maior que um nó (Dask sobre vários nós) remete a Para depois.

### Etapas

- **20a + a pasta parcial por tarefa do 20c:** são correções (a segunda perde trabalho);
  primeiro, numa patch. Junto, o `zeit doctor`. — **Feito** (2.3.0: ficou num commit só,
  sem patch publicada, porque o resto da fase veio logo atrás)
- **20c:** job array, `--shard`, `SIGTERM`, `zeit tiles status`, `zeit slurm`. — **Feito** (2.3.0)
- **20d** e **20f**. — **Feito** (2.3.0)
- **20b**, depois da medição. — **Feito** (2.3.0; a medição mudou o plano, ver abaixo)
- **20e:** o `torch` opcional é a quebra; vai com a minor que juntar o resto ou sozinho,
  com aviso. — **Feito** (2.3.0, com nota no README e na instalação)

### O que foi feito, e onde fugiu do plano

- **20a:** uma regra só, no core (`parallel::decide`), que o Python lê (`_core.parallel.detect`,
  `zeit/_threads.py`): `ZEIT_NUM_THREADS` > `OMP_NUM_THREADS` > `SLURM_CPUS_PER_TASK` (só onde
  o processo vê mais processadores: cluster sem cgroup) > afinidade e cota; um processador
  livre só no desktop. O aviso fica só para o `OMP_NUM_THREADS` num job (o `ZEIT_NUM_THREADS`
  é o que os tiles definem para cada processo) e sugere os processadores do job, não os do
  nó. `zeit doctor` / `zeit.doctor()`, e a raiz dos caches (`ZEIT_CACHE_DIR`, XDG,
  `%LOCALAPPDATA%`), com o cache antigo em `~/.cache/zeit` ainda usado.
- **20b, medido** (LandTrendr, 2048 × 2048 × 40 anos, 20 processadores): dividir as threads
  pelos blocos no scheduler de threads é **2,3× mais lento** (10,1 s contra 4,3 s), porque o
  core tem um pool por número de threads, por processo: blocos simultâneos com `-1` já
  dividem o mesmo pool, sem aninhar nada. O problema real era outro: o nanny do
  `distributed` exporta `OMP_NUM_THREADS=1` (para o BLAS), e o zeit obedecia: com poucos
  blocos por worker, processadores parados (6,0 s contra 4,3 s). Então, no lugar da divisão:
  dentro de um worker do `distributed`, `-1` é o `nthreads` do worker (antes do
  `OMP_NUM_THREADS`, depois do `ZEIT_NUM_THREADS`); BEAST, EWMACD e recovery passaram a
  resolver as threads dentro do bloco (antes, no cliente). Os conselhos de `n_jobs=1` com o
  Dask saíram da documentação. Achado de passagem: o `LocalCluster` deixa
  `OMP_NUM_THREADS=1` no processo que o criou (documentado).
- **20c:** PBS e LSF não dizem quantas tarefas o array tem: lá é `--shard I/N` (no Slurm, sem
  nada). A divisão fica em `.zeit-tiles/split.json`, para o reenvio de `--array=3,17` pegar
  os mesmos tiles. O `--mem` do `zeit slurm` foi medido: o `save_raster` escreve uma faixa de
  blocos por vez, então a memória segue os blocos de uma faixa (no máximo um por
  processador) e a largura do tile, não as threads: LandTrendr 1,6 GB (2048 colunas, 40
  anos), CCDC **19,2 GB** num tile de 1024 colunas com 200 datas × 6 bandas (≈ 31 bytes por
  valor de entrada de um bloco: o histórico em float64, as cópias contíguas e os
  coeficientes). O script diz como chegou ao número e que `--chunk-size` menor pede menos.
- **20d:** `zeit fetch weights|tiles|embeddings` (`zeit.fetch_weights`, `zeit.fetch_tiles`);
  o registro dos pesos saiu de `zeit.ai` para `zeit/_weights.py` (sem torch). Mensagens de
  sem internet nos pesos, embeddings, STAC e Earth Engine; `initialize_gee` aceita conta de
  serviço e, sem terminal, explica em vez de esperar.
- **20e:** todas as dependências (numpy, numba, rasterio, pyarrow, scikit-learn, torch) só
  publicam manylinux_2_28 (x86_64 e aarch64): um wheel manylinux2014 do zeit não instalaria
  em glibc 2.17 de qualquer jeito. Ficou documentado (Apptainer, ou Rust sem root). ARM:
  `ubuntu-24.04-arm` na matriz. Imagens: `.github/workflows/containers.yml` publica
  `ghcr.io/sacridini/zeit-cdts:<versão>` (CPU, amd64 e arm64, construídas nativas) e
  `:<versão>-gpu` a cada tag.
- **20f:** `docs/tutorials/hpc-slurm.md`.

## Fase 21: threads justas numa máquina compartilhada — **Feito** (2.4.0; 21b em parte)

Pedida em 2026-10-25. Depois da Fase 20, `n_jobs=-1` está certo no desktop (todos os
processadores menos um) e num job de cluster (todos os que o job recebeu: com
`--cpus-per-task=8`, 8). Falta o caso do meio: uma máquina que várias pessoas usam ao mesmo
tempo, fora de um scheduler. Um servidor Windows acessado por Remote Desktop, um servidor
Linux por SSH, o nó de login de um cluster. Ali `-1` toma a máquina inteira para uma pessoa
só. A meta é que o padrão divida a máquina com quem está nela, sem permissão de admin, e
diga o que fez.

### O que já está certo (não muda)

- **Num job, `-1` é o que o job pediu.** Com cgroup ou afinidade (o comum), o processo só
  vê os processadores do job; sem eles, vale o `SLURM_CPUS_PER_TASK`. Ninguém reserva um
  processador num job.
- **A ordem:** `n_jobs` > `ZEIT_NUM_THREADS` > threads de um worker do `distributed` >
  `OMP_NUM_THREADS` > o job. A heurística nova entra só depois de tudo isso, no lugar do
  "todos menos um" do desktop.

### Buracos pequenos do 20a

- **Job sem `--cpus-per-task`:** num cluster sem cgroup, `--ntasks=8` não define
  `SLURM_CPUS_PER_TASK`, e o zeit usaria o nó inteiro. Ler `SLURM_CPUS_ON_NODE` como reserva
  (ou `SLURM_JOB_CPUS_PER_NODE`), quando for menor que os processadores visíveis.
- **PBS e LSF:** `NCPUS` (PBS Pro; ele também exporta `OMP_NUM_THREADS`) e
  `LSB_DJOB_NUMPROC` (LSF), com a mesma regra do `SLURM_CPUS_PER_TASK`.

### Detectar a máquina compartilhada, sem admin

| | Sinal | Sem admin? |
| :--- | :--- | :--- |
| Windows | Sessão remota: `GetSystemMetrics(SM_REMOTESESSION)` | sim |
| Windows | Edição Server: `wProductType` de `RtlGetVersion` | sim |
| Windows | Sessões **ativas** de outros usuários: `WTSEnumerateSessions` (o que o `quser` usa) | **conferir** num host RDS real |
| Linux/macOS | Usuários logados: `/var/run/utmp` (o que o `who` lê) | sim, legível por todos |
| Linux/macOS | Sessão por SSH: `SSH_CONNECTION` | sim |
| Cluster | Slurm instalado (`sbatch` no PATH, `/etc/slurm`) e fora de um job: nó de login | sim |
| Todos | Carga dos outros processos: load average, `GetSystemTimes` | sim |

### A regra proposta

- **Divisão pelos usuários ativos, não fração fixa.** Processadores ÷ usuários distintos
  ativos (pelo menos 1): 48 processadores e 3 pessoas dão 16 cada; de madrugada, sozinho,
  fica o padrão do desktop. Uma fração fixa (1/3) desperdiça a máquina quando ela está vazia.
  Decidir entre as duas antes de implementar; a divisão é a recomendada.
- **Só sessões ativas.** No Windows, sessões RDP desconectadas ficam abertas por dias e não
  contam (`WTSActive`, não `WTSDisconnected`). No Linux, usuários distintos do utmp.
- **Usuários distintos, não sessões.** O mesmo usuário em duas janelas conta uma vez. Uma
  máquina pessoal acessada por RDP, com só o dono nela, não é limitada.
- **Nó de login:** compartilhado por definição (muitas vezes com limites do próprio cluster):
  um padrão modesto (por exemplo, 4 threads ou a divisão, o que for menor), e a mensagem
  sugere rodar num job (`srun`, `zeit slurm`).
- **Dizer sempre.** Um aviso uma vez por processo, como o do `OMP_NUM_THREADS`: "máquina
  compartilhada (3 usuários ativos): 16 de 48 processadores; `ZEIT_NUM_THREADS` ou `n_jobs`
  mudam isso". E uma linha no `zeit doctor` com os usuários contados e o motivo. Sem isso, a
  mesma análise fica 3× mais lenta sem ninguém saber por quê. O resultado não muda, só a
  velocidade.
- **Configuração persistente por usuário:** `zeit config threads 12` (ou `auto`), guardada no
  `ZEIT_CONFIG_DIR`, para quem não quer depender de variável de ambiente (no Windows, a
  variável de sistema precisa de admin; a de usuário, não). Entra na ordem logo depois do
  `ZEIT_NUM_THREADS`.
- **No core em Rust** (`parallel::decide`), para Python e core continuarem concordando: a
  contagem de usuários entra como mais uma entrada da função pura (testável com valores
  fixos), e a leitura (utmp, WTS) fica em `detect()`, uma vez por processo ou com cache de
  alguns segundos.

### Para uma segunda etapa: a carga da máquina

Limitar aos processadores livres (load average menos o que o próprio zeit usa) é tentador,
mas o zeit veria as próprias threads como concorrência e encolheria sozinho; descontar o
próprio processo (`os.times`, `GetProcessTimes`) é mais frágil. Primeiro a contagem de
usuários; a carga só se a contagem não bastar.

### Riscos

- **A heurística errar** e deixar uma análise mais lenta sem motivo: por isso usuários
  distintos e ativos, o aviso e o `zeit doctor`.
- **Contas de serviço** (no Linux, `who` só lista logins interativos, o que é o certo; no
  Windows, conferir que sessões de serviço não aparecem como ativas).
- **`/proc` com `hidepid`** e `utmp` ausente em contêineres: sem o sinal, vale o padrão de
  hoje.

### Etapas

- **21a:** os buracos do 20a (`SLURM_CPUS_ON_NODE`, `NCPUS`, `LSB_DJOB_NUMPROC`): correção,
  numa patch.
- **21b:** conferir `WTSEnumerateSessions` sem admin num servidor Windows com RDS e o utmp
  num servidor Linux; decidir divisão ou fração.
- **21c:** a regra no core, o aviso, o `zeit doctor`, `zeit config threads`, a documentação
  (a seção Threads da API, o tutorial de HPC sobre o nó de login).

### O que foi feito, e onde fugiu do plano

- **21a:** os processadores do job saem das variáveis do scheduler dele (só dentro de um job
  daquele scheduler, e só quando o processo vê mais processadores, como antes): Slurm
  `SLURM_CPUS_PER_TASK` > `SLURM_CPUS_ON_NODE` > `SLURM_JOB_CPUS_PER_NODE` (só na forma
  uniforme, `8` ou `8(x2)`: `8(x2),4` não diz qual é este nó); PBS `NCPUS` (Pro) e
  `PBS_NUM_PPN` (Torque, a mais); LSF `LSB_DJOB_NUMPROC` (o total do job: num job de vários
  hosts sem cgroup, pode passar do deste nó). A primeira que existe decide. O core passou a dar
  `job_processors`, e o Python não lê mais o `SLURM_CPUS_PER_TASK` por conta própria (o aviso
  do `OMP_NUM_THREADS` usa os dele). Mudança pequena: o `SLURM_CPUS_PER_TASK` fora de um job
  deixou de contar.
- **21b, conferido:** `WTSEnumerateSessionsW` + `WTSQuerySessionInformationW` (nome e
  domínio) funcionam sem admin num Windows 11 Pro (conta só em `BUILTIN\Users`, token Medium),
  e batem com o `quser` (1 usuário, `console`, Active). **Falta conferir num Windows Server com
  RDS e várias sessões de verdade.** No Linux (Ubuntu no WSL), o utmp é legível por todos e dá
  o mesmo que o `who`; o `/run/systemd/sessions` também, mas cada sessão tem ao lado um FIFO
  (`1.ref`) que trava quem o abre: o leitor pula o que não é arquivo comum (há teste com
  `mkfifo`). **Falta conferir num servidor Linux com vários usuários por SSH.** Decidido: a
  divisão pelos usuários ativos, não a fração fixa.
- **21c:** a regra no core (`decide` recebe um `Host`: processadores, usuários e de onde vieram,
  scheduler instalado, `zeit config threads`); a leitura fica em `host()`, guardada por 30 s
  (`_core.parallel.refresh()` a descarta). Fora de um job, sem variável e sem confinamento:
  mais de um usuário distinto ativo divide os processadores (48 e 3 dão 16, nenhum reservado);
  um só, o desktop de antes. Usuários: utmp (`USER_PROCESS`, usuários distintos), sem ele as
  sessões do logind de classe `user*` que não estão `closing`; no Windows, sessões `WTSActive`
  por `domínio\usuário`. Nó de login: Slurm, PBS ou LSF instalado (`SLURM_CONF`,
  `PBS_CONF_FILE`, `LSF_ENVDIR` ou os arquivos de sempre em `/etc`) e fora de um job: no máximo
  4 threads (`LOGIN_THREADS`), ou a divisão se der menos. Aviso uma vez por processo
  (`_warn_shared`), uma linha `users with a session` no `zeit doctor` (fora de um job) e a
  configuração quando existe.
- **`zeit config threads N|auto`** (`zeit/_config.py`, o `config_dir` saiu de `_tiles/_group.py`
  para lá): `config.toml` com linhas `chave = valor`, lido pelo core também. **Fugiu do plano
  na ordem:** fica depois das threads de um worker do `distributed` (que é mais específico) e
  **não vale dentro de um job** (com o home compartilhado do cluster, um `threads = 4` posto
  no nó de login cortaria todos os jobs). Ordem final: `n_jobs` > `ZEIT_NUM_THREADS` > worker >
  `zeit config threads` (fora de job) > `OMP_NUM_THREADS` > variáveis do job > a regra nova.
- **Fica de fora:** macOS não conta usuários (o utmpx tem outro formato; vale o padrão de
  antes). Uma sessão RDP desconectada não conta, mesmo com um processo dela ainda rodando
  (como planejado). Um processo sem sessão (serviço, tarefa agendada) divide pelos outros,
  sem contar a si mesmo. A carga da máquina (segunda etapa) não foi feita.
- Documentação: a seção Threads da API (a ordem nova e "A machine several people use at
  once"), `zeit config` no `cli.md` (seção 24), o nó de login e as variáveis de PBS/LSF no
  tutorial de HPC, o README.

## Fase 22: folds espaciais (blockCV, kNNDM) e o perfil de erro pelo DI (CAST)

Pedida em 2026-10-29 (anotada no mesmo dia, a partir do tutorial
https://hannameyer.github.io/CAST/articles/cast02-AOA-tutorial.html). Hoje `zeit.train_di` /
`zeit.aoa` (`zeit/_aoa.py`, `zeit-core/src/aoa.rs`) batem com o CAST 1.0.4 até 1e-13, com
folds, LPD e pesos pela importância, mas os folds vêm prontos de quem chama, e o
`train_classifier` não faz validação cruzada. A meta: folds espaciais numa função só (as
formas do blockCV, Valavi et al. 2019, MEE 10:225, doi 10.1111/2041-210X.13107, e o kNNDM,
Linnenbrink et al. 2024, GMD 17:5897), que entram no `train_classifier`, no `train_di` /
`aoa` e no perfil de erro (o `errorProfiles` do CAST): o mapa do erro esperado. Como sempre,
pelos artigos e pela documentação (o núcleo é GPL-2.0-only; não traduzir o código do CAST nem
o do blockCV), e contra os dois no R.

### O que se conferiu antes (CAST 1.0.4, como caixa-preta)

- **Mahalanobis** (`method = "MD"`): é a euclidiana depois de branquear os dados padronizados
  pela covariância do treino padronizado (Cholesky): o DI do treino e o dos pontos novos batem
  com o CAST até 1e-14 num teste de 60 pontos e 4 variáveis com 5 folds. Os pesos não mudam
  nada (a distância não muda com a escala das variáveis; o CAST dá o mesmo com e sem pesos).
  Cabe no k-d tree de hoje: branquear uma vez, o resto igual.
- **`errorProfiles`**: os pontos do treino ordenados pelo DI (o do treino, o de fora do fold), a
  métrica (RMSE; acurácia para classes) numa janela móvel de `window.size = 5`, e uma curva
  ajustada a ela: `scam` (monótona, `k = 6`, `m = 2`) ou `lm`. `multiCV` refaz a validação com
  folds de agrupamentos no espaço das variáveis, de 3 até leave-one-out, para cobrir mais DI.
- **`knndm`**: agrupa as coordenadas do treino (hierárquico Ward ou k-means) em q grupos, de k
  até N, junta os grupos em k folds (nenhum com mais de `maxp = 0,5` dos pontos) e escolhe o q
  que minimiza o W de Wasserstein entre a distribuição das distâncias ao vizinho mais próximo
  na validação (teste até treino, Gj*) e a da predição (área a predizer até o treino, Gij). A
  área vem de pontos dados ou de uma amostra regular de 1000 dentro dela. Também no espaço das
  variáveis.
- No R: CAST 1.0.4, caret e sf instalados; **faltam `blockCV` e `scam`** (CRAN) para os
  benchmarks.

### A API proposta

- **`zeit.spatial_folds(samples, method=..., k=5, ...)`** devolve um `SpatialFolds`: o fold de
  cada ponto (`.folds`, -1 em nenhum), os vizinhos tirados do treino de cada um (`.exclude`, só
  no buffer) e, quando há, o W do kNNDM; é um splitter do scikit-learn (`split`,
  `get_n_splits`), então serve no `cross_val_predict` e no `GridSearchCV` de quem quiser. Com
  `.plot()`. Métodos:
  - `"blocks"`: hexágonos (padrão) ou quadrados de lado `size` (nas unidades do CRS), sorteados
    em k folds (`selection="random"`), em sequência (`"systematic"`) ou em xadrez
    (`"checkerboard"`, k = 2); com `label=`, `iterations` sorteios e fica o que equilibra mais
    as classes entre os folds.
  - `"buffer"`: deixar um de fora sem os vizinhos a menos de `size`.
  - `"clusters"`: k-means das coordenadas, ou das variáveis (`space="feature"`, com `data`).
  - `"knndm"`: o kNNDM, com a área a predizer dada por `data` (o raster: amostra regular das
    células com valor), por pontos (`prediction_points=`) ou, no espaço das variáveis, pelos
    valores do raster.
- **`zeit.autocorrelation_range(data, sample=5000)`**: o alcance da autocorrelação de cada
  banda (variograma empírico de uma amostra de pixels, ajustado como exponencial), o
  `cv_spatial_autocor` do blockCV; `size=None` nos blocos usa a mediana. Do PARTS só se
  aproveitam o `Correlation` e o otimizador: o `fit_correlation` dele ajusta correlações entre
  séries, não o variograma de um mapa.
- **`train_classifier(..., folds=None)`**: com folds (um `SpatialFolds`, rótulos, ou o nome de
  um método), as predições fora do fold (`cross_val_predict`) ficam em `zeit_cv_` e os folds em
  `zeit_folds_`; as coordenadas das amostras sempre em `zeit_xy_` (com o CRS). O `train_di`
  com o modelo usa os folds dele (o `useCV` do CAST).
- **`train_di` / `aoa`**: `folds` aceita um `SpatialFolds` (o buffer tira os vizinhos do treino
  de cada ponto, o `CVtrain` do CAST) e `distance="mahalanobis"`.
- **`zeit.error_profile(model, ...)`** (ou `observed=`, `predicted=`, `folds=`, `train=`, para
  um modelo de fora, como as redes do Janus): um `ErrorProfile` com a janela móvel, a curva
  (`calibration="monotone"`, padrão, ou `"linear"`), `.predict(aoa)` (o mapa do erro esperado,
  ou da acurácia para classes), `.save()` e `.plot()`. A curva monótona é uma P-spline com a
  restrição de forma por penalidade assimétrica (Bollaerts, Eilers & van Mechelen 2006), no
  `zeit-core`; contra o `scam` a curva fica parecida, não igual (outra base, outro critério).
- Na documentação: os folds servem para escolher o modelo e calibrar a AOA; a acurácia do mapa
  continua sendo a da amostra probabilística (`zeit.accuracy`; Wadoux et al. 2021).

### Etapas

- **22a:** Mahalanobis no `train_di` / `aoa` e, no core, os folds com vizinhos tirados (CSR por
  ponto), para o buffer.
- **22b:** `spatial_folds` com blocos, buffer e agrupamentos, e `autocorrelation_range` (o
  variograma no core).
- **22c:** o kNNDM (Gj*, Gij e o W no core; os agrupamentos pelo SciPy e pelo scikit-learn,
  com as threads presas ao `n_jobs`).
- **22d:** `train_classifier(folds=)` com as predições fora do fold; o `train_di` pelo modelo.
- **22e:** `error_profile`, a curva monótona no core, o mapa do erro esperado; `multiCV` se
  couber.
- **22f:** contra o CAST (`knndm`, `errorProfiles`, `trainDI(method = "MD")`) e o blockCV
  (`cv_spatial`, `cv_buffer`, `cv_spatial_autocor`) em `benchmarks/vs_originals/`; o tutorial e
  a API.

### O que foi feito, e onde fugiu do plano

- **22a:** `distance="mahalanobis"` no `train_di` / `aoa` (no core, o `whiten` do `TrainDi`:
  L⁻¹ da covariância do treino padronizado, aplicado ao treino uma vez e a cada pixel ao
  padronizar; uma variável combinação linear das outras é recusada, com o motivo) e o
  `Exclude` (CSR) dos vizinhos tirados de cada ponto. Três casos novos no
  `make_aoa_cast_fixtures.R` (MD sem folds, MD com folds e pesos, leave-one-out com buffer pelo
  `CVtrain`): todos batem com o CAST 1.0.4 a ~1e-14, como os de antes.
- **22b:** `zeit.spatial_folds` (`zeit/_folds.py`) com `"blocks"` (hexágonos de topo pontudo,
  `size` a distância entre centros vizinhos, ou quadrados; a grade começa no canto dos pontos;
  ao acaso fica o sorteio de menor qui-quadrado entre os folds e o k-ésimo dos pontos, de cada
  classe com `label`), `"buffer"` (o `cKDTree` do SciPy) e `"clusters"` (k-means do
  scikit-learn com as threads presas ao `n_jobs` pelo `threadpoolctl`). O kNNDM fica para o 22c,
  como planejado. Um CRS geográfico vira a zona UTM. `zeit.autocorrelation_range` com o
  variograma no core (`variogram.rs`: os pares por ponto em paralelo e somados em ordem, o mesmo
  resultado com qualquer número de threads; para a escala fixa, pepita e patamar por mínimos
  quadrados ponderados, ≥ 0, e a escala por grade + seção áurea no log). **Em aberto para o
  22f:** num ruído suavizado por uma janela de L, o alcance prático (3a) dá 1,5 a 1,9 L e a
  escala a dá 0,6 L; qual dos dois o blockCV chama de alcance (e qual usar como tamanho do
  bloco) se decide contra ele.
- **22c:** `method="knndm"`. No core (`knndm.rs`): Gij, Gj* (o vizinho mais próximo de outro
  fold, pelo k-d tree do `aoa` com um filtro nas folhas, que não muda a poda) e o W (∫|F₁ − F₂|,
  um Wasserstein de ordem 1). **O W é o do CAST:** medido pelo zeit nos folds do CAST, dá o W
  dele (`tests/data/make_knndm_cast_fixtures.R`, os dois exemplos da documentação, a 1e-12).
  **Fugiu do plano, ou a documentação não dizia:** (1) os q tentados são até 100, em
  progressão geométrica de k a N (`candidates`), não todos; (2) os q grupos viram k folds pelo
  maior primeiro no fold com menos pontos (ao acaso entre tamanhos iguais), descartando o que
  passa de `maxp`; (3) não há o teste "Gij ≤ Gj, então CV aleatória" do CAST: q = N já é uma
  k-fold aleatória, e o W decide. No exemplo agrupado de 1000 pontos o zeit chega a W 0,57
  (hierárquico) e 0,53 (k-means) contra 0,69 do CAST, q 69 contra 65, em 0,18 s contra 2 s; nos
  pontos ao acaso, os dois dão uma k-fold aleatória (W 0,15 e 0,13, o sorteio). O k-means é
  um ajuste por q (4,6 s ali); o hierárquico é um só, mas a memória cresce com N².
- **22d:** `train_classifier(folds=)` aceita um `SpatialFolds` de todas as amostras (recortado
  às que caem num pixel com todas as features, os vizinhos do buffer renumerados), rótulos,
  uma coluna das amostras ou o nome de um método (rodado só nas amostras mantidas: as de fora
  formariam folds próprios, o que o teste pegou). A validação é um laço próprio sobre o
  `split`, com `clone` do modelo, e não o `cross_val_predict`: ele recusa folds que não são
  partição (pontos em nenhum fold). Sempre guarda `zeit_y_`, `zeit_xy_` e `zeit_crs_`; com folds,
  `zeit_folds_` e `zeit_cv_`. O `train_di(model=)` usa os folds do modelo quando não recebe
  outros e o treino vem dele.
- **22e:** `zeit.error_profile` (`zeit/_profile.py`) e a curva no core (`profile.rs`). Conferido
  no CAST como caixa-preta antes: só os pontos com DI ≤ threshold, ordenados pelo DI, janela
  **centrada** de 5 (a métrica com o DI do ponto do meio): 144 pontos dão 140 janelas, como no
  CAST. Com os mesmos pesos (o `varImp` do caret), as janelas batem com o CAST a 1e-13
  (`tests/data/make_error_profile_cast_fixtures.R`, `lm` e `rpart`). **Um bug do CAST, não
  copiado:** na classificação, uma janela com os 5 pontos de uma classe só e todos certos tem
  acurácia 0 no CAST (17 de 145 janelas no caso de teste); aqui 1. Vale relatar ao CAST. A
  curva: P-spline cúbica (k = 6, o padrão do CAST), penalidade nas segundas diferenças com o λ
  por GCV, monotonia pela penalidade assimétrica (κ = 1e8) e, ao fim, o máximo (ou mínimo)
  acumulado dos coeficientes, que deixa a curva exatamente monótona; fora dos dados, uma reta
  com a inclinação da ponta. Contra o `scam` (1.2.23): a 0,9% da amplitude da métrica no caso de
  regressão, edf 2,68 contra 2,35. O `.predict` deixa vazio fora da AOA (a validação não diz
  nada ali), `outside=True` para tudo. **Fica para depois:** `variable="LPD"` (pede o LPD do
  treino) e o `multiCV` (refazer a validação com agrupamentos no espaço das variáveis de 3 até
  leave-one-out).
- **22f:** `benchmarks/vs_originals/folds.py` e `folds.R` (partes `autocor`, `knndm`,
  `profile`, `mahalanobis`), em 1 e 8 threads, no `vs-originals.json`, na página e no gráfico.
  **O alcance, resolvido contra o blockCV:** o `cv_spatial_autocor` chama o `autofitVariogram`
  do automap e devolve o parâmetro `range` do gstat (`var_model[2, 3]`), que no esférico é o
  alcance e no exponencial e no gaussiano é a escala. Nos três mapas de teste ele escolheu
  sempre o esférico; o zeit devolve o alcance prático (3a, 1,73a), mais útil como tamanho de
  bloco, e a escala na coluna `scale`. **Fugiu do plano:** com 15 bandas iguais até o corte o
  alcance curto (3 pixels) dava 1,2 a 1,3 vez o do blockCV; com as bandas do automap (2, 4, 6,
  9, 12, 15, 25, 35, 50, 65, 80 e 100% de 0,35 da diagonal, agora o padrão, `boundaries` no
  lugar de `bins`) e a escolha do modelo entre esférico, exponencial e gaussiano, dá 0,89 a
  1,02 vez (o Stein/Matérn do automap não entrou). Tempos: blockCV 1,6–2,7 s, zeit 0,28 s em 1
  thread e 0,05 s em 8; kNNDM 5000 pontos 40 s contra 0,57 s (as 8 threads quase não ajudam: o
  agrupamento dos candidatos é do SciPy, numa thread), com W 0,267 contra 0,269 (1000 pontos:
  0,572 contra 0,685); `errorProfiles` 0,45 s contra 0,023 s, as janelas a 5e-15 e a curva a
  1,2% da do scam; o Mahalanobis do CAST, 2000 × 100.000 pontos, 909 s contra 0,44 s (1
  thread) e 0,07 s (8), o DI a 3e-13. O `cv_spatial` e o `cv_buffer` do blockCV não foram
  cronometrados: os blocos e o buffer são geometria simples, conferidos à mão nos testes.

## Fase 23: o FORCE no Zeit (e, pelo `zeit-core`, no Janus)

Pedida em 2026-11-06, no dia da mudança para a GPL-3.0-or-later (Zeit 3.0.0). O FORCE (David
Frantz, https://github.com/davidfrantz/force, 3.11.00) é GPL-3.0-or-later em todo
`src/modules`: o código do próprio Frantz entra **por port direto** (sem sala limpa), com o
copyright dele no cabeçalho dos arquivos portados e no `THIRD_PARTY_NOTICES.md`. Não entram
direto os trechos que o FORCE adotou de terceiros sem licença declarada: Fmask (`cloud-ll.c`,
Zhu; o repositório atual do Fmask, github.com/GERSL/Fmask, é MIT, conferido pela API do GitHub
em 2026-11-07, e só a paralaxe, que é do próprio Frantz, foi portada), Ambrals (`brdf-ll.c`, Schaaf), LSReg (`coreg-ll.c`, Yan & Roy), STARFM (`resmerge-ll.c`,
Gao, USDA-ARS), as grades Equi7 e GLANCE, o calculador solar da NOAA (`sun-cl.c`) e o script
de RBF de Rabe (`interpolate-hl.c`). Esses ou têm a licença verificada, ou são refeitos pelo
artigo. O BRDF (Roy et al. 2016, 2017) e a RBF (Schwieder et al. 2016) são simples de refazer
pelo artigo. O STARFM e o calculador solar são, provavelmente, obra do governo dos EUA.

O Janus liga o `zeit-core` direto, então tudo vai para o core em Rust; no Janus fica o
adaptador em `crates/janus-zeit`, o descritor e a interface.

**Referência:** o FORCE 3.11.00 compilado no WSL (env conda `force-ref`, sem sudo), rodando o
`force-higher-level` sobre o mesmo cubo ARD (sintético e real) que o Zeit lê. A meta é a
saída do FORCE dentro da escala em que ele escreve (int16) e **mais rápido que ele** com as
mesmas 8 threads, em `benchmarks/vs_originals/`, no `vs-originals.json` e na página de
validação.

### O que o FORCE tem e o Zeit não

- **Interpolação:** RBF em conjunto (núcleos gaussianos de várias larguras, Schwieder et al.
  2016), harmônica com IRLS, média móvel e linear (o Zeit tem Whittaker, Savitzky-Golay e
  HANTS).
- **Fold:** a série agrupada por ano, trimestre, mês, semana ou dia.
- **STM:** a lista completa de métricas espectrais temporais (Müller et al. 2015); o Zeit tem
  sete, em `temporal_metrics`.
- **Tendência e CAT:** OLS sobre os folds (inclinação, R², significância, RMSE...) e o CAT
  (change, aftereffect, trend; Hird et al. 2016).
- **CSO:** as estatísticas das observações limpas e dos intervalos entre elas por janela
  (Ernst et al. 2018); o Zeit só conta.
- **Padronização** por pixel da série ou dos folds.
- **Métricas polares de fenologia** (Brooks et al. 2020, Forests 11:606): cada observação é
  um vetor (o valor como raio, o DOY como ângulo), o que serve a estações irregulares
  (Cerrado, Caatinga).
- **Ajuste espectral Landsat → Sentinel-2** (Scheffler, Frantz & Segl 2020): 51 grupos
  espectrais, escolhidos pelo ângulo espectral, com regressões embutidas. Dá as bandas de
  borda vermelha a partir do Landsat e complementa o bandpass do HLS.
- **NBAR** (RossThick-LiSparse-Reciprocal com os coeficientes de Roy et al. 2016, 2017) e a
  **correção topográfica** pelo fator C (Kobayashi & Sanga-Ngoie 2008, com MDE).
- **ImproPhe** (Frantz et al. 2016, TGRS): fusão por vizinhos da mesma classe espectral, para
  campos contínuos (ex.: fenologia de MODIS em 30 m) e para ARD; mais o merge do Sentinel-2 de
  20 m para 10 m.
- **Índice de paralaxe do Sentinel-2** (Frantz et al. 2018), contra nuvens falsas em
  superfície clara, e o buffer de nuvem.

### O que não se porta

- **As métricas de paisagem:** cabem no Terraflux.
- **O resto:** ML e textura morfológica pelo OpenCV, as UDFs em Python e R (o Zeit já é
  Python), as grades Equi7 e GLANCE, a infraestrutura de datacube e os parâmetros.
- **O BAP:** o Zeit já tem o de Griffiths et al. 2013; a variante paramétrica de Frantz 2017
  só entra como comparação.

### Etapas

- **23a: a cadeia do TSA.** A interpolação (linear, média móvel, RBF, harmônica) como métodos
  novos da regularização; o fold; as STM completas; a tendência e o CAT sobre os folds; as
  estatísticas de observações limpas; a padronização. Uma peça por vez, cada uma contra o
  FORCE no mesmo cubo.
- **23b: as métricas polares** (antes, ver se Brooks publicou código próprio).
- **23c: a harmonização radiométrica:**
  - o ajuste Landsat → Sentinel-2;
  - o NBAR, cujo trabalho de verdade é ler os ângulos de cada cena (as bandas SZA/VZA do
    Landsat C2 e a grade de 5 km do `MTD_TL.xml` do Sentinel-2);
  - o Tasseled Cap pelos coeficientes de cada sensor, como no plano do Janus. O FORCE aplica
    uma só matriz, ao que parece a de Crist 1985 para o TM.
- **23d: a família ImproPhe** e o merge de 20 m para 10 m (talvez no lugar do STARFM do item
  "Para depois").
- **23e (opcional):** a correção topográfica com MDE, junto com a C e a SCS+C do plano do
  Janus; o índice de paralaxe e o buffer de nuvem.
- **23f: o coregistro** (pedido em 2026-11-06, para o Zeit e depois o Janus). Alinha cada cena a
  uma referência por pontos de controle (o deslocamento por correlação de janelas, a
  transformação ajustada a eles). O caminho certo é escolher entre duas fontes:
  - o `coreg-ll.c` do FORCE tem o cabeçalho do Frantz, mas é a adaptação do LSReg de Yan & Roy
    (2018), de licença indefinida. Ou se confirma a licença com os autores, ou se refaz em sala
    limpa pelo artigo (Yan, Roy et al. 2016, RSE; 2018);
  - ou se porta o AROSICS (Scheffler et al. 2017, Apache-2.0, que já está no plano do Janus),
    cuja correlação de fase no domínio da frequência serve também a pares Landsat/Sentinel-2.

  Comparação contra o original escolhido, nos deslocamentos e na imagem reamostrada. No Zeit: uma
  função sobre o cubo (`zeit.coregister(cube, reference)`), que devolve as cenas alinhadas e os
  deslocamentos por data. No Janus: a ferramenta em Preparação de dados, com os vetores de
  deslocamento como camada.
- **23g: a correção atmosférica** (pedida em 2026-11-06, para o Zeit e depois o Janus). Do nível
  1 (Landsat C1/C2 L1, Sentinel-2 L1C) à reflectância de superfície, como o `force-l2ps`: a AOD por
  alvos escuros e a base do AERONET, o vapor d'água, o ozônio, a transferência radiativa com
  adjacência, e o MDE para a pressão e o terreno.
  - **Licença:** `atmo-ll.c`, `aod-ll.c`, `gas-ll.c`, `radtran-ll.c` e `atc-ll.c` são do Frantz
    (GPL-3) e entram por port direto. O resto se resolve à parte:
    - o calculador solar da NOAA (`sun-cl.c`) se refaz pelas fórmulas publicadas (feito na 23g, primeira parte: `solpos.rs`, em sala limpa);
    - o Fmask (`cloud-ll.c`) fica de fora: o Zeit já tem o seu;
    - o BRDF segue o NBAR da 23c.
  - **Entradas:** os leitores de metadados do L1 (MTL do Landsat, `MTD_MSIL1C.xml` e
    `MTD_TL.xml` do Sentinel-2), a base de vapor d'água (a do MODIS, que o FORCE gera com
    `force-lut-modis`, ou o vapor do próprio Sentinel-2 pela banda 9), o MDE (Copernicus GLO-30
    pelo STAC).
  - **Acesso:** o L1C do Sentinel-2 está no Earth Search; o L1 do Landsat C2 pede login no USGS
    (o Planetary Computer só tem o L1 do MSS). Começar pelo Sentinel-2.
  - **Comparação:** contra o `force-l2ps` nas mesmas cenas, e contra o L2A da ESA e o L2 do USGS
    como referência independente.
  - **Ordem:** depois da 23c, que traz os ângulos e o NBAR, e da 23f. É a etapa maior da fase:
    cerca de 6 mil linhas no FORCE.
  - **No Janus:** a ferramenta que leva uma pasta de L1 a ARD, com o MDE e o vapor como entradas.
- **Em cada etapa:** a ferramenta no Janus, a página no site e a linha na validação contra os
  originais.

### O que foi feito, e onde fugiu do plano

- **Referência:** o FORCE 3.11.00 compila no WSL num env conda (`force-ref`, OpenCV 4 e GDAL
  3.9 presos; `source ~/force-ref-work/env.sh`). Duas armadilhas: com `OMP_NUM_THREADS` menor
  que as threads de cálculo + 2 (no mínimo 4) o FORCE não escreve nada e não avisa; e o tempo
  do estágio de cálculo só sai com um shim de `LD_PRELOAD` (`force_time_ms.c`) que faz o
  `time()` contar milissegundos. Os scripts estão em `benchmarks/vs_originals/force_tsa*`.
- **23a:** `zeit.temporal_metrics` (as 16 métricas e o fold por ano, trimestre, mês, semana e
  dia), `standardize`, `interpolate` (linear, média móvel, RBF e harmônica com IRLS, port do
  bisquare do GSL), `linear_trend`, `cat` e `clear_observations`, no core em
  `rust/zeit-core/src/tsa/`. Contra o FORCE em 10 000 pixels: igual ou ±1 no int16 dele. As
  diferenças são de propósito e estão documentadas:
  - o t de Student exato no lugar da aproximação de Hill;
  - a penalidade do CAT compara penalizado com penalizado (um port literal em Python
    reproduz os pixels em que o passo muda: 15% no anual, 70% no mensal);
  - o CSO calcula tudo sobre os mesmos k intervalos e mantém a última janela;
  - NaN onde o FORCE converte um indefinido;
  - os pixels em que a IRLS não converge em 100 iterações (0,9%) não são reprodutíveis entre
    FORCE, GSL e Zeit. O core os aponta em `harmonic_iterations`, que devolve 65535.

  Tempo em 250 000 pixels × 325 datas, contra o estágio de cálculo do FORCE (1 / 6 threads):

  | Produto | 1 thread | 6 threads |
  |---|---|---|
  | harmônica | 10× | 9× |
  | folds | 19× | 14× |
  | TRY+CAY | 3,1× | 4,8× |
  | STM | 4,2× | 4,4× |
  | CSO | 3× | 3× |
  | RBF | 2× | 2,8× |
  | linear | 1,2× | 0,5× |
  | média móvel | 0,4× | 1,3× |

  A linear e a média móvel ficam abaixo do FORCE em algum caso. O tempo do FORCE para elas
  está dentro do ruído da subtração dos estágios, e o limite é a banda de memória.
- **23b:** `zeit.polar_metrics`, as 39 métricas do FORCE, adaptativas e fixas, iguais às dele,
  com buracos e outros limiares. As datas saem em dias desde 1º de janeiro do ano da banda.
  Tempo: 1,9× / 3,3× (39 métricas: 1,4× / 3,7×).
  - Contra o pacote R dos autores (PolarMetrics 0.1.0, GPL ≥ 3), as oito métricas comuns
    batem quando se descontam duas coisas:
    - o início do ano: uma amostra de diferença em 60% dos pixels;
    - a leitura dos passos: o pacote data a estação no ano rotacionado, mas lê `v[es2ls]` na
      série não rotacionada (`calc_metrics.R` 165 e 290-295). Parece defeito da 0.1.0; não
      foi confirmado com os autores.
  - Um port literal do `calc_metrics` mostra que essas são as únicas diferenças. O Zeit é
    156× mais rápido com 1 thread e 730× com 8.
- **23c, o ajuste espectral:** `zeit.spectral_adjust`, port direto do `spec-adjust-hl.c`
  (Scheffler, Frantz & Segl 2020). Leva Landsat 4-9 e MODIS às dez bandas do Sentinel-2A, com o
  red edge previsto. As tabelas são geradas do fonte do FORCE e conferidas por checksum.
  - Uma diferença de propósito: a primeira busca do FORCE pula o cluster 9 e deixa o global
    vencer primeiro. O Zeit faz as duas buscas como a segunda, que é o que o artigo descreve.
  - Com `force_search=True`, as duas buscas como as do FORCE: igual a ele em 100% dos 49 milhões
    de valores int16 de cada sensor (LND08, 07 e 05). No padrão, 1,6 a 2,3% passam de 1, e são
    exatamente as observações em que as duas buscas escolhem diferente.
  - Tempo: 2,5× o cálculo do FORCE com 1 e 6 threads.
  - O MODIS não foi comparado: o TSA do FORCE o recusa (11 bandas). O SpecHomo não foi rodado:
    seus classificadores são arquivos dill de 218 MB, de licença não declarada, que executam
    código ao carregar.
- **23c, o NBAR:** `zeit.nbar`, o fator c de Roy et al. (2016, 2017), escrito em sala limpa pelos
  artigos e pelo guia do HLS (o `brdf-ll.c` do FORCE vem do Ambrals, sem licença). Os kernels e
  os fatores c batem com as tabelas da especificação a 5e-7.
  - `zeit.sentinel2_angles` lê os ângulos da grade de 5 km do `MTD_TL.xml`, funde os detectores e
    interpola para a grade do cubo. Uma folha leva 2,2 s com 8 threads.
  - Contra o próprio HLS v2.0:
    - L30: em todo bin de zênite e azimute de visada, a razão do HLS fica a 0,0083 do c do Zeit
      (inclinação de 0,98 a 1,07);
    - S30: do red edge ao SWIR, a 0,010-0,021 depois do offset de cada janela;
    - o visível do S30 não bate, e a diferença fica com as correções atmosféricas (Sen2Cor e
      LaSRC);
    - os ângulos do sol batem a 0,03°.
  - Os ângulos do Landsat ficam com quem tem as bandas do L1 (login no USGS).
  - No caminho apareceu um defeito do `build_time_series`: o L2A do Earth Search já vem com o
    offset do baseline 04.00 tirado (`earthsearch:boa_offset_applied`), e o Zeit o tirava de novo
    (−0,1 na reflectância). Corrigido no 6301355.
- **23c, o Tasseled Cap:** `zeit.tasseled_cap`, com brilho, verdor, umidade e o TCD do FORCE
  (B − G − W).
  - Por padrão, a matriz de Crist (1985) em todo sensor, com a aritmética do FORCE. É igual a ele
    em 100% dos valores (Sentinel-2A e Landsat 8, 7 e 5).
  - `coefficients="sensor"`: Huang et al. 2002 para o ETM+ e Baig et al. 2014 para o OLI, iguais
    às tabelas do RStoolbox a 1e-7. A tabela do TM no RStoolbox tem dois sinais do SWIR1 trocados
    em relação ao artigo; o Zeit segue o artigo.
  - O Sentinel-2 fica com Crist, como no FORCE. A matriz de Shi & Xu (2019) é de 13 bandas do
    L1C, B1, B9 e B10 incluídas (conferido na transcrição do ee_extra, Apache-2.0), e o L2A não
    tem essas bandas. O agente tinha proposto uma versão de 6 bandas tirada da memória, que não
    batia com nada publicado; foi descartada.
  - `TCB`, `TCG`, `TCW` e `TCD` também em `compute_indices` e no Earth Engine.
  - Tempo: 3,6× o FORCE com 1 thread e 2,4× com 6, num kernel do core que soma em float32 na ordem
    do FORCE (sem FMA) e escreve cada saída uma vez. A versão em numpy ficava em 0,8× com 6
    threads, limitada pela memória.
- **23d, o ImproPhe:** `zeit.improphe`, o CF-ImproPhe e o L2-ImproPhe do FORCE (Frantz et al.
  2016), port direto do `improphe-hl.c` e do `pca-cl.c`. O STARFM do `resmerge-ll.c` é código do
  USDA com termos próprios e ficou de fora; o merge de 20 m para 10 m do Sentinel-2 veio depois
  (o item seguinte).
  - O `pca` do FORCE projeta os dados na transposta da matriz de autovetores, e o resultado
    depende dos sinais que o GSL dá a eles. Por isso o `gsl_eigen_symmv` do GSL 2.7 foi portado
    linha a linha.
  - Com `force=True`, igual ao FORCE em todos os valores quando ele usa a CBLAS de referência do
    GSL. Com o OpenBLAS do build de referência, 99,997-100%.
  - Duas armadilhas achadas no caminho:
    - no conda-forge, `libgslcblas.so.0` aponta para o OpenBLAS; a CBLAS do GSL é o
      `libgslcblas.so.0.0.0`;
    - o `hypot` do Rust no Windows não é corretamente arredondado como o da glibc, e isso mudava
      os autovetores. O port tem um `hypot` próprio.
  - O L2IMP do FORCE 3.11.00 não roda como lançado: os produtos do sensor secundário nunca são
    preenchidos. A comparação usa uma cópia do build com isso corrigido.
  - O padrão do Zeit são as componentes principais do artigo. Nos dados sintéticos, nenhuma das
    duas projeções ganha sempre, e a do FORCE muda de qualidade com os sinais dos autovetores.
    `pca="force"` fica como opção.
  - Tempo: 1,2× a 2,4× o estágio de cálculo do FORCE, com 1 e 6 threads, nos raios de 10, 20 e
    50 pixels.
- **23d, o merge de 20 m para 10 m:** `zeit.sentinel2_resmerge(cube, method="regression"|"improphe",
  clear=None, force=False)`, port direto do `resolution_merge_1` e do `resolution_merge_2`
  (`improphe_resmerge`) do `resmerge-ll.c` do FORCE (Frantz, GPL-3). O STARFM do mesmo arquivo
  ficou de fora, como previsto.
  - Como os 20 m chegam aos 10 m no `force-l2ps`: o `read-ll.c` lê cada banda de 20 m com o
    `GDALRasterIO` direto no buffer de 10 m, cujo reamostrador padrão é o vizinho mais próximo,
    isto é, cada pixel vira quatro iguais. A função do Zeit recebe o cubo já nessa grade.
  - Regressão: o ajuste de mínimos quadrados de 25 pixels (janela 5x5, o pixel na própria janela;
    "off" fora, nuvem e sombra dentro; linhas `(1,0,0,0)` com `y=0` completam a janela) é o
    `gsl_multifit_linear` do GSL 2.7 portado à operação: balanceamento de colunas,
    `gsl_linalg_SV_decomp_mod`, Golub-Reinsch, CBLAS de referência sem FMA, e o `hypot` correto do
    port do autossolver. A matriz é a mesma nas seis bandas; o Zeit decompõe uma vez por pixel, e
    o resultado é o das seis decomposições do GSL.
  - Igual ao FORCE em todos os valores com `force=True`, nos dois métodos (6 bandas x 245.534
    pixels, numa cena sintética de 500x500 com sem-dado, nuvens, sombras, espectros constantes e
    zeros). Não há módulo do FORCE que rode isso sobre ARD (só o `force-l2ps`), então a comparação
    é com um harness em C (`benchmarks/vs_originals/force_resmerge/`) com as funções do FORCE
    copiadas literalmente, atrás de shims de arrays, ligado estaticamente ao GSL 2.7 real e à
    CBLAS de referência (a armadilha do OpenBLAS no `libgslcblas.so.0` outra vez).
  - Onde fugiu do plano: com `force=False` (o padrão) a regressão não lê as predições anteriores
    como vizinhas. O FORCE escreve a predição de volta no `toa_` durante a varredura, então a
    ordem decide (com OpenMP é uma corrida). `force=True` faz a varredura em linha, em um thread.
    A diferença é grande: 11 a 20 números digitais em média na cena sintética, até 490.
    Conferido contra um `lstsq` do numpy (1e-4 DN). Também, o Zeit não tem DataArray lazy aqui
    (um cubo dask é computado) e aceita `bands=`, `scale=` e `nodata=` como o `spectral_adjust`.
  - Tempo (máquina carregada por outros builds, 93-96%, então indicativo): a regressão do Zeit
    é 5,9x o FORCE com 1 thread e 7x com 4; o ImproPhe é 0,6x o C do FORCE (inclui as conversões
    do Python).
- **23e, a correção topográfica:** `zeit.topographic_correction(cube, dem, sun_zenith=,
  sun_azimuth=, method="c"|"scs+c", sample=, min_slope=5, min_sample=100)`, no core em
  `rust/zeit-core/src/topocorr.rs` (o Janus liga direto). Só das fórmulas publicadas, sem copiar
  código de ninguém: inclinação e aspecto pelo kernel 3x3 de Horn (1981), `cos i`, e a correção C
  (Teillet, Guindon e Goodenough 1982) e a SCS+C (Soenen, Peddle e Coburn 2005), com a reta
  `rho = b + m cos i` ajustada por banda e por data e `c = b / m`.
  - **O C-factor do próprio FORCE (`topo-ll.c`) ficou para a 23g:** ele está amarrado aos termos
    de radiação da correção atmosférica dele, e esta função é a correção empírica genérica, que
    roda em qualquer cubo de reflectância.
  - Decisões que o plano não fixava:
    - o CRS tem de ser projetado (unidade linear convertida para metros; geográfico é um erro que
      manda reprojetar);
    - o MDE tem de estar exatamente na grade do cubo (erro com `rio.reproject_match` na mensagem,
      nada é reamostrado);
    - na borda do MDE o vizinho que falta é a célula mais próxima e a diferença é de um lado só,
      sobre uma célula (o GDAL com `-compute_edges` faz outra coisa, e o terra deixa NA);
    - a amostra padrão é "pixels com inclinação >= 5 graus" (em terreno plano `cos i` é o mesmo em
      todo pixel e não diz nada do relevo; num cenário quase plano puxaria a reta por um só
      aglomerado), e uma máscara dada é usada como veio;
    - banda sem ajuste (menos de `min_sample` pixels, `cos i` sem variância ou `m <= 0`) é copiada
      com um aviso que nomeia a data, a banda e o motivo, com `topo_c` NaN;
    - pixel com `cos i + c < 0,01`, numerador não positivo, ângulo do sol faltando ou inclinação
      NaN fica como estava;
    - o `c` de cada banda e data sai como a coordenada `topo_c`;
    - o sol vem de número, sequência por data, `DataArray` por pixel (a saída de
      `sentinel2_angles` serve), ou `"scene"` (bandas `SZA`/`SAA` do cubo, que não são
      corrigidas, ou metadados `sun_zenith`/`sun_elevation`/`sun_azimuth`).
  - Contra a saída dos outros: a inclinação e o aspecto iguais ao `terra::terrain` a 8e-6 e 5e-5
    graus e ao `gdaldem` a 2,5e-4 (float32 do GDAL) por dentro; o `topCor(method = "C")` do
    RStoolbox, com a inclinação e o aspecto do Zeit, igual a 4e-7 relativo quando a reta usa os
    mesmos pixels (imagem de 100x100, que ele amostra inteira) e 0,3 a 4,5% de diferença em
    1000x1000, onde ele ajusta numa amostra aleatória de 10 000 pixels. Não havia MDE real no
    disco: o terreno é sintético (`benchmarks/vs_originals/topocorr.py` e `.R`).
  - Tempo de uma data de 2000x2000x6, a chamada inteira: 0,35 s com 1 thread e 0,12 s com 4
    (indicativo: a máquina não estava ociosa). O RStoolbox leva 0,41 s em 1000x1000x6 numa
    amostra de 10 000 pixels; o Zeit, 0,087 s usando todos.
  - Onde fugiu do plano: um cubo dask é lido em memória (a reta precisa de uma data inteira), e a
    SCS+C devolve `rho cos s` num terreno lambertiano de `c` zero, não `rho`, porque é assim que
    ela é definida; só a C leva de volta ao `rho` plano.
- **23e, a paralaxe e o buffer de nuvem:** `zeit.cloud_displacement_index(cube, potential=None)`,
  `zeit.parallax_clouds(cube, potential, variability=None, saturated=None, bright=None,
  return_cdi=False)` e `zeit.buffer_mask(mask, distance, units="m"|"px", resolution=None,
  force=False)`, no core em `rust/zeit-core/src/parallax.rs` (o Janus liga direto). Port direto,
  com o copyright do Frantz, do `cloud_parallax` do `cloud-ll.c` do FORCE (o Cloud Displacement
  Index de Frantz, Haß, Uhl, Stoffels e Hill 2018, RSE 215:471-481), do `gauss_kernel`, do
  `covar_recurrence`, da `variance`, da fila e do `buffer_` (círculo do ponto médio) do código
  cruzado.
  - **A licença:** o `cloud-ll.c` inteiro é derivado do Fmask do Zhu, mas só o passo da paralaxe
    é do próprio Frantz, e só ele foi portado. Nada do Fmask entrou: o `cloud_parallax` consome
    as saídas dele, que no Zeit são entradas. O repositório atual do Fmask
    (github.com/GERSL/Fmask) é MIT (conferido pela API do GitHub em 2026-11-07), mas nenhuma
    parte dele foi usada; isso fica no `THIRD_PARTY_NOTICES.md`.
  - **O que o `cloud_parallax` lê e como o Zeit trata cada entrada:** `pcp_` (pixels de nuvem
    potencial do Fmask) é `potential`, uma máscara dada; `var_` (probabilidade de variabilidade
    x 10000, `short`) é `variability`, um float em [0, 1] arredondado para esse inteiro, ou, se
    não vier, `1 - max(|NDVI|, |NDSI|, brancura)` da fórmula publicada de Zhu e Woodcock (2012,
    RSE 118:83-94), escrita do artigo e não de código, recortada em [0, 1] (NDVI com B8A e
    vermelho, NDSI com verde e B11; o ajuste de saturação do artigo, NDVI positivo e NDSI
    negativo viram 0 onde há saturação, usa a máscara `saturated`, já que o Sentinel-2 L1C/L2A
    traz a saturação nas bandas de qualidade, e não há nada a ajustar sem ela); `brt_` (pixels
    brilhantes, média de azul, verde e vermelho acima de 1500) é o filtro final, que remove
    nuvem não brilhante, e vira `bright`, dada ou calculada das três bandas; a saturação do
    QAI, que adiciona pixels de nuvem antes do filtro, vira `saturated`. `clr_`, `lnd_`,
    `nclear`, `nland`, `npix`, `ncloud` e `cc` não são lidos pela função (o `cc` e o `ncloud` só
    são escritos), e não são entradas.
  - O CDI fica na grade de 20 m em que é calculado, como no FORCE (o FORCE não o devolve; um
    gancho de uma linha no harness o entrega à comparação). Só os blocos com pixel de nuvem
    potencial têm CDI, e só se houver mais de dois na janela 7x7; o resto é NaN (o -9999 do
    FORCE).
  - **O buffer:** o `buffer_` do FORCE desenha, a partir de cada pixel verdadeiro, o disco do
    círculo do ponto médio (um pouco mais gordo que o disco: 89 pixels para `r = 5`, o `(5, 1)`
    entra). O raio em pixels é `int(CLOUD_BUFFER / resolução)` (300 m por padrão; 40 m para
    sombra e 20 m para neve), truncado, e é isso que `units="m"` faz. O FORCE só bufferiza os
    pixels a pelo menos `r` das bordas e depois troca a máscara pelo que desenhou: o pixel
    verdadeiro a menos de `r` da borda **se perde**, e a nuvem encostada na borda fica sem
    buffer. `force=True` reproduz isso; o padrão mantém todos e recorta o disco na borda.
    O Zeit não desenha de cada pixel: cada linha de saída procura a fonte mais próxima nas
    linhas do disco, então o tempo quase não depende da área da nuvem.
  - Onde fugiu do plano: não há `force=` em `parallax_clouds`, porque não há o que escolher (as
    unidades `short`, o `float` e o `double`, a ordem das somas, e as threads do FORCE não
    correm); só `buffer_mask` tem. Há `saturated=` e `bright=` além do que o plano previa. Em
    tamanho ímpar o FORCE escreve fora dos vetores (anda de dois em dois e indexa a grade de 20 m
    por `i / 2`); no Zeit a última linha ou coluna ímpar não faz parte de nenhum bloco. Um cubo
    dask é computado.
  - Igual ao FORCE em todos os valores: a máscara de nuvem e o CDI bit a bit (cena sintética de
    512x512 com nuvens deslocadas entre as bandas, manchas urbanas sem deslocamento, sem-dado,
    saturados e não brilhantes, mais quatro cenas), e `buffer_mask(force=True)` contra o
    `buffer_` em raios de 1 a 30. Harness em C com as funções do FORCE copiadas literalmente
    (`benchmarks/vs_originals/force_parallax/`). Tempo (máquina carregada, indicativo): a
    paralaxe no core do Zeit igual à do FORCE (246 ms com 1 thread numa cena de 2048x2048;
    449 ms com as conversões do numpy), o buffer de raio 30 em 6x o FORCE.
- **23f, o coregistro global:** `zeit.coregister(cube, reference, *, window_size=256,
  window_position=None, max_shift=5, max_iter=5, band=None, ref_band=None, resampling="cubic",
  nodata="auto", min_reliability=None, n_jobs=-1)`, que devolve `(aligned, shifts)`, no core em
  `rust/zeit-core/src/coreg.rs` (o Janus liga direto; o `rustfft` 6, MIT ou Apache-2.0, faz as
  FFTs). Port do `COREG` global do AROSICS 1.14.0 (Scheffler, Hollstein, Diedrich, Segl e Hostert 2017,
  Remote Sensing 9(7):676; Apache-2.0, Daniel Scheffler e o GFZ Potsdam; sem arquivo NOTICE), com o
  cabeçalho e a linha no `THIRD_PARTY_NOTICES.md`. Por data: a janela de casamento (o centroide da
  sobreposição, recortada nela, levada à grade pelo piso das bordas), o espectro de potência cruzado
  deslocado em precisão simples (`F0 conj(F1) / (|F0| |F1| + eps)`, `eps = max|F1| 1e-15`, FFT da
  maior potência de 2 dentro da janela), o deslocamento inteiro e sua validação (a janela da
  referência deslocada virtualmente, até `max_iter` vezes), o subpixel pelos máximos laterais do
  pico, o teste de `max_shift`, a confiabilidade e o SSIM (o do scikit-image com os padrões, nas
  janelas reescaladas a 0-1) antes e depois. A cena é movida com o kernel de warp do
  `load_raster(..., like=)` (o port do GDAL, cúbico) para a grade do próprio cubo; o `shifts` é um
  DataFrame com o deslocamento em pixels e em unidades do mapa, a confiabilidade, os dois SSIM, o
  sucesso e o motivo, a janela e o tamanho da FFT.
  - **Por que o AROSICS e não o `coreg-ll.c` do FORCE:** a origem do `coreg-ll.c` (a adaptação do
    LSReg de Yan e Roy) não tem licença clara, e o arquivo não foi aberto. O AROSICS é Apache-2.0,
    portanto entra no Zeit GPL-3.0-or-later, e serve também a pares de sensores diferentes.
  - **Igual ao AROSICS:** contra o AROSICS 1.14.0 num env conda à parte (`arosics-ref`), em 11
    pares com deslocamento achado (ruído de valores de 200 x 200 a 4096 x 4096, deslocamentos
    inteiros e fracionários, uint16 com margem sem dado, borda diagonal sem dado, tamanhos ímpares,
    a imagem `camera` do scikit-image), o inteiro, a janela, o tamanho da FFT, a confiabilidade e o
    SSIM são iguais e o deslocamento difere em 2,1e-7 pixel no máximo (ruído da precisão simples
    de duas bibliotecas de FFT); nos 2 pares sem deslocamento (acima do `max_shift`, constante) os
    dois falham. Não há cena de satélite no repositório (os GeoTIFFs dos exemplos têm 25 x 25).
    A estimativa leva 10 ms contra 29-94 ms do AROSICS (35 contra 174 ms em 4096 x 4096).
  - **Onde fugiu do plano:** (1) as duas imagens precisam estar na mesma grade (o mesmo CRS
    projetado, o mesmo tamanho de célula, origens a um número inteiro de células); o AROSICS
    reamostra a janela da outra imagem quando não estão, e o Zeit pede `load_raster(..., like=)`
    antes, com um erro que diz isso. (2) A sobreposição é a dos pixels válidos (nem NaN nem
    NoData), não a dos polígonos de pegada; o AROSICS preenche os buracos da pegada e o Zeit não,
    então uma nuvem mascarada como NaN é evitada pela janela, ou a data falha. O ramo do AROSICS
    que encolhe a janela a partir de uma caixa de uma unidade só roda por ruído de arredondamento
    e ficou de fora; o ponto representativo do shapely virou o pixel válido mais próximo do
    centroide. (3) O AROSICS (`align_grids=False`) só move a origem do geotransform; o Zeit
    reamostra para a grade do cubo, que é o que uma série pede. (4) Uma data que falha nas
    checagens do AROSICS (sem dado em comum, sem casamento, acima do `max_shift`, sobreposição de
    16 x 16 ou menos) fica como estava, com `success=False` e o motivo, em vez de um erro; o
    AROSICS aplica qualquer deslocamento que passe nelas, e o `min_reliability` é a opção do Zeit
    para recusar os fracos. (5) Um quirk do AROSICS foi mantido de propósito: no laço de novas
    tentativas, um deslocamento achado por uma nova tentativa fica com parte inteira `(0, 0)`.
  - **O que não tem:** a reamostragem da janela em grades diferentes e máscaras de dado ruim por
    entrada (o `COREG_LOCAL` veio na parte seguinte, abaixo).
- **23f, o coregistro local:** `zeit.coregister_local(cube, reference, *, grid_res=200,
  window_size=(256, 256), max_shift=5, max_iter=5, min_reliability=60, tie_point_filter_level=3,
  rs_max_outlier=10, rs_tolerance=2.5, rs_random_state=0, warp="auto", order=None, min_points=5,
  band=None, ref_band=None, resampling="cubic", nodata="auto", arosics_compat=False, n_jobs=-1)`,
  que devolve `(aligned, tie_points)`: a cena no próprio grid, com cada data deformada, e uma tabela
  com todos os pontos de todas as datas. No core em `rust/zeit-core/src/coreg_local.rs` (o laço dos
  pontos e os filtros) sobre o `coreg.rs` (o casamento de cada ponto, com a `Overlap` e o
  planejador de FFT compartilhados; a `coregister_with`), com a ligação em `zeit-py/src/coreg.rs`.
  Port do `COREG_LOCAL` do AROSICS 1.14.0 (`CoReg_local.py`, `Tie_Point_Grid.py`; Apache-2.0, a
  linha do `THIRD_PARTY_NOTICES.md` estendida): a grade `np.arange(0, tamanho + grid_res,
  grid_res)` nos cantos dos pixels do alvo, o ponto mantido onde cai em dado das duas imagens, o
  `COREG` de cada um com a janela centrada nele, as saídas por ponto (`ABS_SHIFT`, `ANGLE`,
  `SSIM_IMPROVED`, a confiabilidade, o SSIM antes e depois, o tamanho da janela) e os filtros na
  ordem do `Tie_Point_Refiner` (confiabilidade, SSIM e RANSAC, com a busca do limiar do AROSICS em
  unidades do mapa, até `rs_max_iter` = 15). Os pontos usados viram GCPs (a posição do pixel do
  alvo, o ponto mais o deslocamento em unidades do mapa) e a data é deformada pelo GDAL (o
  `reproject` do rasterio): `tps`, o que o AROSICS sempre usa (`gdal.Warp(tps=True)`), ou
  polinomial de ordem 1 a 3 (ou a escolha do GDAL). Os pontos e as datas rodam em threads do core
  (um pool do rayon do helper `parallel`; as datas em threads do Python que dividem o mesmo pool).
  - **Igual ao AROSICS:** contra o `COREG_LOCAL` 1.14.0 do `arosics-ref`, em 7 pares (6 sintéticos
    de 777 x 1001 a 2048 x 2048, com um campo suave de até 3 pixels, manchas de textura trocada,
    sem feição e deslocada, uint16 com margem sem dado e borda diagonal, tamanho ímpar, grade
    fina, e a `camera` do scikit-image deformada por um campo), com 19 a 165 pontos cada, os mesmos
    pontos são colocados e casam, as janelas são iguais, os deslocamentos diferem em 2e-6 pixel no
    máximo (2e-3 em um ponto da imagem natural, de 8 bits), a confiabilidade em 8e-5 e o SSIM em
    2e-5 (3e-4 em 8 bits), as flags dos três filtros são idênticas com `arosics_compat=True` e a
    imagem deformada, dos mesmos GCPs, difere em 1e-3 no máximo (1 em uint16; até 6 em 0,01% das
    células de 8 bits). O RANSAC é o `ransac` do scikit-image com o `default_rng` do numpy
    reproduzidos no core (PCG64, `SeedSequence`, `Generator.choice(n, 6, replace=False)`, conferidos
    com a saída do numpy), então as amostras e o número de inliers em cada limiar são os do
    AROSICS. Tempo (máquina carregada por outra sessão, indicativo): os pontos 4,5 a 12 vezes mais
    rápidos em 1 thread contra `CPUs=1` e 11 a 26 vezes em 4 contra `CPUs=4`.
  - **Um bug do AROSICS 1.14.0, achado na comparação:** quando os filtros de confiabilidade ou de
    SSIM já marcaram pontos, o `_RANSAC_outlier_detection` atribui as flags do RANSAC (uma por
    ponto que ele recebeu, de 0) com `inGDF['outliers'] = outliers` a uma tabela indexada pela
    posição na tabela toda, e o pandas alinha por rótulo: a flag k cai na linha de rótulo k e não
    no k-ésimo ponto restante, então bons pontos são descartados e outliers ficam (7 a 26 pontos
    diferentes em 4 dos 7 pares). O padrão do Zeit marca os pontos que o RANSAC achou;
    `arosics_compat=True` reproduz a atribuição do AROSICS, só para comparar.
  - **Onde fugiu do plano:** (1) A API: a `window_size` é int ou um par de valores iguais (a janela
    é quadrada), `min_points` e `rs_random_state` entram, e a `warp="auto"` é `"tps"`, porque o
    AROSICS não escolhe entre polinomial e TPS (usa sempre a TPS; a polinomial é uma opção do
    Zeit). (2) Uma data com menos de 5 pontos de controle (`min_points_local_corr`) fica como
    estava e sinalizada, como pedido; o AROSICS corrige então globalmente com a média dos pontos.
    (3) Mais de 7000 pontos de controle: 7000 igualmente espaçados (o AROSICS sorteia 7000, por
    um limite do GDAL). (4) O `rs_timeout` (20 s de relógio) não é mantido; com 5 ou 6 pontos para
    o RANSAC, onde o AROSICS dá erro ou resultado vazio, nenhum ponto é marcado. (5) A
    sobreposição continua sendo a dos pixels válidos, e agora a janela que toca uma borda diagonal
    ou um buraco cresce a partir do ponto, um pixel de cada lado (o ramo do AROSICS de uma caixa de
    uma unidade, que eu tinha dito rodar só por ruído e deixado de fora na parte global: roda
    porque a caixa do `boxObj` é o retângulo das coordenadas do polígono recortado). Sem ele um
    ponto do par com borda diagonal falhava onde o AROSICS casa, com uma janela de 162 x 164; com
    ele a janela é igual, e o ramo vale também para a parte global. (6) O SSIM depois do
    deslocamento, nas janelas que tocam a borda da imagem, usa os valores crus nas células sem dado
    (os arrays mascarados do numpy mantêm o valor bruto na normalização, e o filtro do scikit-image
    os lê); e o pixel de origem inválido deixa a célula sem dado, como o kernel do GDAL. Os dois
    ajustes, achados pelos pares com borda, não mudam nenhum dos 13 pares da parte global. (7) O
    aviso de mais de 70% de pontos marcados e a `max_points` não foram portados.
  - **O que não tem:** a opção `max_points` (sorteio de um subconjunto dos pontos), a correção
    global pela média dos pontos quando são poucos, e a ferramenta no Janus.
- **23g, primeira parte (transferência radiativa):** as peças puras da correção atmosférica do
  FORCE 3.11.00 (David Frantz, GPL-3.0-or-later), portadas para o core em
  `rust/zeit-core/src/radtran.rs` (os dados em `radtran_tables.rs`, gerado por
  `tools/gen_radtran_tables.py` a partir do `table-ll.c`; o `zeit.atmospheric_correction` e a API
  pública vêm nas partes seguintes, aqui só a ligação mínima `zeit._core.radtran.radtran_eval`, para
  a comparação). Portado: todo o `radtran-ll.c` (`molecular_optical_depth`, `aod_elev_factor`,
  `mod_elev_factor`, `mod_elev_scale`, `aod_elev_scale`, `optical_depth`, `scatt_transmitt`,
  `path_ref`, `sphere_albedo`, `env_weight_aerosol`, `env_weight_molecular`, `env_weight`,
  `backscatter`, `phase_molecular`, `phase_aerosol`, `wvp_transmitt`, `ozone_transmitt`,
  `gas_transmitt`, `fresnel_reflection`, `illumin`, `c_factor_emp`, `c_factor_com`, `f_factor`),
  `wavelength` e `E0` do `table-ll.c` com as tabelas que elas leem (E0 de Thuillier, absorção do
  vapor d'água e do ozônio, comprimentos de onda e a resposta espectral relativa das 56 bandas:
  Landsat 4, 5, 7 e 8, mais Sentinel-2A e 2B; o FORCE aponta o Landsat 9 para as linhas do 8 e o
  Sentinel-2C/2D para as do 2A; as bibliotecas de espectros de aerossol do `table-ll.c` não entram,
  nenhuma das peças as lê), `ozone_amount` do `gas-ll.c`, `localtime2gmt` e `standard_sunzenith` do
  `sunview-ll.c`, e do `cross-level/` a parte de dia do ano do `date-cl.c`. O `sun-cl.c` não é
  portado: a posição do sol (`sunpos`) é `solpos.rs`, em sala limpa, de Meeus e da documentação da
  NOAA. O `brdf-ll.c` fica fora (código do Ambrals, de licença a
  verificar), e a parte do `gas-ll.c` e do `sunview-ll.c` que mexe com bricks e metadados vem com a
  API.
  - **Igual ao C em todos os valores, bit a bit:** 7.077.563 valores de 27 funções numa grade
    grande de ângulos, AOD, profundidade óptica molecular, altitude, vapor, ozônio, as 56 bandas,
    dia do ano, latitude e longitude: 7.077.563 iguais bit a bit, 0 com 1 ulp de diferença, 0 com
    mais. Ficam de fora o `sunpos` e o zênite do `standard_sunzenith`, que não são do FORCE: contra
    ele, em graus, o zênite difere 0,012 em média e 0,09 no máximo (de dia, 0,012 e 0,068), e o
    azimute de dia 0,066 em média. A diferença é do FORCE: o dia juliano dele é `float`, em passos de
    um quarto de dia, e a declinação erra até 0,05 grau perto dos equinócios (dente de serra de 6 h;
    nas horas múltiplas de 6 os zênites batem em 1e-4 grau, e a diferença com sinal tem média zero
    em toda faixa de zênite). Além de ~82 graus de latitude o `standard_sunzenith` vira `INT_MIN`
    horas e os dois lados calculam um sol sem sentido. O
    harness em C (`benchmarks/vs_originals/force_radtran/`) compila o `radtran-ll.c`, o `table-ll.c`,
    o `sun-cl.c` e o `date-cl.c` do FORCE como estão, com as flags do Makefile do FORCE (`gcc -O3`,
    sem `-ffast-math`), e copia literalmente as três funções do `gas-ll.c` e do `sunview-ll.c` que
    não compilam sozinhas (glibc 2.39; o Zeit rodou no Windows, com a UCRT); o script é
    `benchmarks/vs_originals/force_radtran.py`.
  - **A aritmética do C:** `float` é `f32` e cada variável `float` do C é arredondada onde é
    atribuída; onde o C promove para `double` (`sin`, `exp`, `pow`, literais) o cálculo é em `f64`.
    As armadilhas estão no código: produtos de dois `float` ficam em `float` (por exemplo
    `RSR*WVL` e `RSR*E0` do `wavelength` e do `E0`, `D*(DOY+F)` do `ozone_amount`, os `te*te*te` da
    refração do `sunpos`); a primeira versão do `wavelength` os fazia em `double` e errava 1 ulp em
    5 bandas, o harness achou.
  - **O `sun-cl.c` foi refeito em sala limpa:** o do FORCE foi adotado do calculador solar do NOAA
    ESRL, de licença não verificada, então não foi portado. `solpos.rs` (`sun_position`) vem de uma
    especificação escrita só de Meeus (cap. 7, 25, 28) e da documentação publicada da NOAA, sem abrir
    nenhum código de posição solar; testes: os exemplos 25.a e 28.a do Meeus, os dias julianos do
    cap. 7, propriedades (equinócio, solstício, polos, simetria, deslocamentos de dia). A linha do
    `THIRD_PARTY_NOTICES.md` diz o mesmo.
  - **O que fica diferente de propósito:** os valores da resposta espectral estão guardados só no
    trecho não nulo de cada banda (as somas do C sobre os 1991 comprimentos de onda somam zeros fora
    dele; só um `0*inf` mudaria algo, e o `exp` não dá `inf` com vapor e ozônio não negativos).
    `Date` leva só os campos que o `sunpos` lê (ano, mês, dia, dia do ano, hora, minuto, segundo,
    fuso), com o ano de 365 dias do FORCE.
- **23g, segunda parte (vapor d'água):** o resto do `gas-ll.c` do FORCE 3.11.00, em
  `rust/zeit-core/src/gas.rs`: `wvp_transmitt_lut` (`WvLut::build`, a tabela de 701 vapores por 101
  massas de ar, o `_WVLUT_` do C, agora um valor que se passa), `fun_wvp` e `water_vapor` (o vapor
  de cada bloco de 60 m do Sentinel-2, pela razão das bandas NIR e VAPOR e o simplex de Nelder-Mead),
  `gas_transmittance` e `water_vapor_from_lut` (as LUTs `WVP_AAAA-MM-DD.txt` e `WVP_0000-MM-00.txt`).
  Estruturas mínimas para as próximas partes estenderem: `atc.rs` (`Atc` com os campos que estas
  funções leem, `CoarseBrick` = pilha de bandas numa grade de células grossas, os 256 níveis de
  elevação do `xyz_*`), `qai.rs` (só os bits que o `gas-ll.c` testa: off, sombra, água e o de
  vapor preenchido) e `gsl_nmsimplex.rs` (o `nmsimplex2` do GSL 2.7 em uma dimensão, operação por
  operação; o BLAS de um elemento são as contas simples). Ligação mínima `zeit._core.gas`
  (`water_vapor_scene`, `water_vapor_from_lut`), sem API pública ainda.
  - **Igual ao C, bit a bit, em 7.076.598 valores de 6 cenas sintéticas** (36x30 a 300x240
    pixels, células de 60, 120 e 300 m, sol baixo, uma cena toda de água) mais 300 cenários de LUT
    de arquivos: a LUT de transmitância (6 x 920.413 floats, 0 ulp), o vapor (103.608 `short`),
    o QAI depois do preenchimento (103.608) e a transmitância dos gases das 13 bandas
    (1.346.904), 0 diferenças; `water_vapor_from_lut`, 300 de 300 iguais (99 delas -1: nenhum
    valor, ou o modo estrito). O harness (`benchmarks/vs_originals/force_gas/`) compila o
    `gas-ll.c` do FORCE como está (menos o primeiro `#include`), com `radtran-ll.c` e `table-ll.c`,
    atrás de shims mínimos de `brick_t`, `atc_t`, `meta_t` e `par_ll_t`, contra o GSL 2.7 de verdade
    ligado estaticamente com o CBLAS de referência dele (o `libgslcblas.so` do conda é OpenBLAS); as
    funções de `quality-cl.c`, `brick_base-cl.c`, `utils-cl.c`, `dir-cl.c` e `atc-ll.c` de que ele
    depende entram copiadas literalmente. O script é `benchmarks/vs_originals/force_gas.py`.
  - **Onde o Zeit fica diferente do C, de propósito:** (1) o laço de 60 m do FORCE é um
    `omp for schedule(guided)` em que cada thread leva o vapor do último pixel como início do
    próximo (`w`) e soma `w_sum` e `num` por thread; a saída depende então do número de threads
    (com 4 threads, o FORCE difere do FORCE com 1 em 8.208 dos 72.000 pixels da cena grande, até
    2,09 cm e em média 0,010 cm). O Zeit é o FORCE com uma thread: blocos em ordem de linha, um
    início carregado, uma soma em `f64`; é igual ao FORCE com `OMP_NUM_THREADS=1`, determinístico.
    (2) A LUT é construída fora do `water_vapor` e passada (o FORCE a reconstrói a cada chamada
    numa global); `free_wvlut` é o drop. (3) Blocos na borda (imagem que não é múltiplo de 6) são
    cortados, onde o C lê e escreve além da borda. (4) Onde o C retorna `NULL`/`-1` ou o GSL aborta
    (o handler de erro está ligado no `water_vapor`), o Zeit devolve `Err` ou pula o pixel; uma
    linha de LUT com menos de três campos derruba o FORCE (`atof(NULL)`) e aqui é pulada. (5) O
    centro da cena (longitude e latitude, que o FORCE tira da projeção do brick `xy_sun`) e a data
    entram como argumentos.
  - **Próximas partes:** o `aod-ll.c` (1.837 linhas) em duas sub-etapas. (a) (feita na terceira parte) Os alvos escuros e
    a AOD de cada um: `aodfileread`, `extract_dark_target` (lê `top_t`: DEM binado, iluminação e
    céu visível do `topo-ll.c`, que precisa de um `compile_topography` antes), as bibliotecas de
    espectros (`water_lib`, `land_lib`, `veg_lib`, com as tabelas `_AERO_WATERLIB_` 26x491 e
    `_AERO_LANDLIB_` 34x1991 do `table-ll.c`, que o `gen_radtran_tables.py` ainda não gera),
    `aod_lib_to_target`, `aod_from_target` e `aod_elev_dependency` (o `gsl_min` de Brent). (b) O
    mapa: `aod_linear_fit`, `aod_polynomial_fit` (o `nmsimplex2` do GSL em três dimensões; foram para a terceira parte, onde `aod_from_target` os chama),
    `aod_map`, `interpolate_aod_map` (o `GDALGridCreate` de inverso da distância, que pede um IDW
    igual ao do GDAL) e `compile_aod`. Depois, o `atmo-ll.c` (2.126 linhas), que consome tudo.
- **23g, terceira parte (alvos escuros e AOD):** a primeira metade do `aod-ll.c` do FORCE 3.11.00, em
  `rust/zeit-core/src/aod.rs` (o Brent do GSL em `gsl_brent.rs`; ligação mínima `zeit._core.aod`, sem API
  pública): `aodfileread`, `extract_dark_target` (alvos de água e de vegetação: os testes espectrais, a
  divisão pela grade grossa, os componentes conexos de Chang et al. 2004 e a distância à margem de Meijster
  et al. 2006, ambos do `imagefuns-cl.c`, os espectros decrescentes, a refletância do alvo e do entorno),
  `water_lib` (a `_AERO_WATERLIB_` 26x491 do `table-ll.c`, gerada por `tools/gen_radtran_tables.py` em
  `radtran_tables.rs`, convoluída com a resposta espectral de cada banda), `land_lib`, `veg_lib`,
  `aod_lib_to_target`, `aod_from_target` com `aod_linear_fit` e `aod_polynomial_fit` (o `nmsimplex2` do GSL em
  três dimensões, que `gsl_nmsimplex.rs` ganhou: o `dnrm2`, `ddot` e `daxpy` de referência do CBLAS do GSL),
  `aod_elevation_minimizer` e `aod_elev_dependency` (o `gsl_min_fminimizer_brent` do GSL 2.7, operação por
  operação). O QAI ganhou o bit de nuvem (`qai::cloud`), o `Atc` os campos que estas funções leem (`wvl`,
  `lwvl`, `e0`, `aod_bands`, `dem`, `hp`, `ha`, `sob`, `xy_aod`, `xy_mod`, `xy_pr`, `xy_pa`, `xy_hr`, `xy_ha`,
  `xy_brdf`, `xy_fresnel`, `xy_dem`; o `CoarseBrick` ganhou o domínio de cada banda). O `top_t` (DEM binado,
  declividade, iluminação, céu visível) é uma entrada (`aod::Top`): o `compile_topography` do `topo-ll.c` não
  foi portado.
  - **Igual ao C, bit a bit, em 275.809 valores:** 161.773 de 6 cenas sintéticas (120x90 a 480x440 pixels de
    10 m, células de 150 a 300 m; lagos, um rio cortado pela grade, vegetação, nuvem, sombra, regiões sem dado,
    de 0 a 741 alvos candidatos; os espectros dos alvos vêm do modelo direto da transferência radiativa) com as
    listas de alvos, o AOD de cada espectro da biblioteca, o ajuste (espectro, tipo, R2, coeficientes) e os
    fatores de elevação; 9.703 de 300 listas aleatórias para a dependência da elevação (o Brent); 200 de 200
    arquivos de AOD; 104.133 da segmentação e da distância. O harness (`benchmarks/vs_originals/force_aod/`)
    compila o `aod-ll.c` do FORCE como está, do começo ao fim do `aod_polynomial_fit`, menos o primeiro
    `#include`, com `radtran-ll.c` e `table-ll.c`, atrás de shims de `brick_t`, `atc_t`, `meta_t`, `par_ll_t` e
    `top_t`, contra o GSL 2.7 de verdade ligado estaticamente; as funções do `quality-cl.c`,
    `brick_base-cl.c`, `utils-cl.c` e `imagefuns-cl.c` de que ele depende entram copiadas literalmente. O
    script é `benchmarks/vs_originals/force_aod.py`.
  - **Onde o Zeit fica diferente do C, de propósito:** (1) o FORCE roda os laços com OpenMP: a soma do
    ambiente médio da cena é por thread (`reduction`), e o laço dos alvos do `aod_from_target` dá a cada thread
    UM conjunto de `aodest`, `aodlog` e `aodfit` que o alvo seguinte encontra como o anterior deixou (uma
    entrada que o `aod_lib_to_target` não escreve guarda o valor do alvo anterior); o Zeit é o FORCE com uma
    thread (`OMP_NUM_THREADS=1`): somas na ordem dos pixels, os arranjos levados de alvo em alvo. Na cena
    grande, 4 threads deram os mesmos alvos e AOD. (2) Onde o C imprime e devolve `FAILURE`/`NULL`, o Zeit
    devolve um `AodError`; uma linha do arquivo de AOD com menos de cinco campos (`atof(NULL)` no FORCE) é
    pulada; uma célula grossa menor que o pixel (laço infinito no FORCE) é erro; o minimizador de elevação cuja
    função não é finita (o FORCE segue com um estado não inicializado) é "sem mínimo". (3) O tipo sombra está
    desligado no FORCE ("until further notice") e aqui também; a `_AERO_LANDLIB_` (34x1991) não é gerada: o
    `land_lib` não a lê (devolve um espectro de zeros). (4) O `print_dark_object` (só com `FORCE_DEBUG`, só
    imprime) não foi portado.
  - **Falta:** o `compile_topography` do `topo-ll.c`; depois o `atmo-ll.c` (2.126 linhas), que consome tudo (ver
    a quarta parte).
- **23g, quarta parte (mapa de AOD):** a segunda metade do `aod-ll.c` do FORCE 3.11.00: `aod_map` (a média por
  célula da grade grossa, com o R2 ao quadrado como peso e o AOD de cada alvo levado à elevação média da cena),
  `interpolate_aod_map` (o inverso da distância do `GDALGridCreate` do GDAL e o filtro passa-baixa 3x3 nas células
  com visada) e `compile_aod` (a orquestração: o arquivo de AOD ou o fallback global, as bandas do AOD, a extração,
  o AOD por alvo, a dependência da elevação, o mapa, ou o fallback se nenhum alvo valer), em
  `rust/zeit-core/src/aod.rs`; o IDW em `rust/zeit-core/src/gdal_grid.rs`, um port de `alg/gdalgrid.cpp` e
  `alg/gdalgridavx.cpp` do GDAL **3.9.3** (a versão do env `force-ref`; MIT, nos avisos). O `Atc` ganhou `aod`,
  `aodmap` e `xy_interp`; a ligação mínima `zeit._core.aod` ganhou `compile_scene` e `idw_grid` (sem API pública).
  - **O que o FORCE passa ao GDAL e o caminho portado:** `GDALGridCreate(GGA_InverseDistanceToAPower, <opções de
    "invdist": potência 2, suavização 0, sem elipse de busca, sem limite de pontos, nodata 0>, k pontos (colunas e
    linhas inteiras das células com estimativa), 0, nf-1, 0, ne-1, nf, ne, GDT_Float64)`, uma banda por vez. Com
    essas opções o `GDALGridContextCreate` escolhe `GDALGridInverseDistanceToAPower2NoSmoothingNoSearchAVX` (o
    SSE se `GDAL_USE_AVX=NO` ou sem AVX; o `double` escalar só se a alocação falhar), e esse caminho **não é em
    `double`**: coordenadas e valores viram `float`; 16 pontos por vez entram em 8 raias de `float` (cada raia soma
    o termo do primeiro vetor e depois o do segundo), as raias são somadas da esquerda para a direita, os pontos
    que sobram entram um a um (aí o teste de r2 é contra um `double`, no laço vetorial contra um `float`), e o
    `1/r2` do laço vetorial é o `_mm256_rcp_ps`, a aproximação do hardware (erro relativo até 1,5 * 2^-12), não
    uma divisão. Os nós são `xmin + (i + 0,5) * (xmax - xmin) / nx`: com `xmax = nf - 1` não caem no centro das
    células (uma esquisitice do FORCE, reproduzida). As threads do GDAL (`GDAL_NUM_THREADS`) repartem as linhas;
    cada célula é calculada por uma thread com todos os pontos na mesma ordem, então o resultado não depende do
    número de threads (conferido no código; o harness roda com 1).
  - **Igual ao C, bit a bit, em 195.593 valores:** 143.903 células de 240 grades do `GDALGridCreate` de verdade
    (1x1 a 60x50, de 0 a 600 pontos, faixa dinâmica de sete décadas; os blocos de 16, as sobras, o nó sobre um
    ponto, sem pontos) contra o `gdal_grid.rs`, e 51.690 valores de 16 execuções do `compile_aod` do FORCE como
    está (11 cenas: as quatro da terceira parte, um alvo só, um alvo numa grade 2x2, só água, só vegetação, alvos
    que falham no ajuste, nenhum alvo, tudo nuvem; com e sem arquivo de AOD, e `doaod` desligado) contra o do
    Zeit: o mapa de AOD final por banda e célula, `xy_interp`, `atc->aod`, `Hp`, `Ha`, `xy_Ha`, `aod_bands`, `aodmap`
    e o código de retorno. O harness (`force_aod/`) agora compila o `aod-ll.c` inteiro (menos o primeiro
    `#include`) contra o GDAL 3.9.3 de verdade (`-lgdal`), `OMP_NUM_THREADS=1` e `GDAL_NUM_THREADS=1`.
  - **Onde o Zeit fica diferente do C:** (1) **o `rcpps` depende da CPU:** a Intel e a AMD têm tabelas diferentes
    para a aproximação do recíproco, e o GDAL (portanto o FORCE) dá mapas de AOD diferentes em uma e outra (por
    cerca de 1e-3 relativo na célula); em x86-64 o Zeit executa a mesma instrução (`_mm_rcp_ss`, a forma escalar,
    mesma tabela), então na mesma CPU é o bit do GDAL (aqui, um i5-13600K, o mesmo no WSL e no Windows); em outras
    arquiteturas usa `1/x` exato, e difere. (2) Só o caminho AVX do GDAL foi portado: com `GDAL_USE_AVX=NO` ou
    sem AVX o GDAL usa o SSE (4 raias, outra ordem de soma) e o Zeit não acompanha. As outras opções do
    `GDALGridCreate` (elipse, `max_points`, outras potências, o quadtree) não são usadas pelo FORCE e não foram
    portadas. (3) O `compile_aod` devolve os alvos (o FORCE os libera) e não imprime a mensagem final; as
    posições do centro da cena e o dia do ano entram como parâmetros (`AodParams`), como no `aodfileread`.
  - **O que o `atmo-ll.c` vai precisar:** o `compile_topography` do `topo-ll.c` (hoje o `aod::Top` é uma entrada
    sintética) e do `Atc` os campos que `compile_aod` deixa prontos: `aod` (por banda), `aodmap`, `xy_aod` (o
    mapa), `xy_interp`, `hp`, `ha`, `xy_ha`, `aod_bands`; os que o `atmo-ll.c` vai somar são `xy_Ts`, `xy_Tv`, o
    albedo esférico, as funções de fase e `Hr` por célula (alguns já existem como `xyz_*`, `xy_pr`, `xy_pa`).
- **23g, quinta parte (topografia do FORCE):** o `topo-ll.c` do FORCE 3.11.00 (David Frantz, GPL-3.0-or-later)
  inteiro, em `rust/zeit-core/src/topo.rs`: `ocean_topography`, `smooth_topography`, `exposition_topography`,
  `stats_topography`, `illumination_topography`, `compile_topography`, `cfactor_topography` e
  `average_elevation_cell` (`free_topography` é o drop), com as funções de `stats-cl.c` que ele chama
  (`covar_recurrence`, `variance`, `covariance`, `linreg_coefs`). O `Top` do `aod.rs` agora é o `topo::Top` de
  verdade (`dem`, `slope`, `aspect`, `ill`, `sky`, `c`; o `aod.rs` o reexporta e os testes dele não mudaram). Não
  é o `topocorr.rs` (C e SCS+C do Zeit, pelos artigos, com o kernel de Horn em metros), que não foi tocado: o
  FORCE usa o kernel de Horn também, mas em `float`, com o DEM suavizado antes, e guarda slope e aspect em radianos
  x 10000 (`ushort`). O `Atc` ganhou `xyz_tss`, `xyz_tsd`, `dem.cnum` e a banda `S_ZEN`; o `qai.rs`, os
  setters do "off", da inclinação e da iluminação. A ligação mínima é `zeit._core.topo.scene` (sem API
  pública).
  - **O que o `compile_topography` faz:** (1) o DEM já na grade da cena (ou plano, 0 m, sem `FILE_DEM`); (2) o oceano:
    todo pixel sem dado depois de um pixel de 0 m, varrendo cada coluna para baixo e para cima e cada linha para a
    direita e para a esquerda, vira 0 m; (3) a suavização por média de caixa de (2k+1)^2 pixels, `k = (int)(30/res)`,
    sem os pixels sem dado, só se a resolução é menor que 30 m; (4) slope e aspect de Horn em `float` (o numerador em
    `float`, dividido por `8*res` em `double`), em radianos x 10000, a flag de inclinação do QAI se o slope passa de
    2 graus, a flag "off" onde a janela 3x3 tem pixel sem dado, e as bordas copiadas do vizinho para dentro (ou "off"
    se ele é); (5) mínimo, máximo + 1 m e média da elevação em km sobre os pixels ligados, 255 classes, o DEM
    classificado; falha se o DEM sai de -500 m a 9000 m (o `atc.dem` já está preenchido); (6) o ângulo de iluminação
    com os ângulos do sol da célula grossa sob o pixel, `-10000` onde "off", a flag de iluminação do QAI (3 sombra
    profunda, 2 pobre, 1 moderada) e o sky view `10000 - slope/pi*10000`. O `cfactor_topography` estima o C da
    SWIR2 por pixel iluminado: o C teórico (`h0*f*ms`) onde o terreno é plano (slope <= 2 graus) ou há menos de 3
    vizinhos parecidos, o empírico (intercepto/inclinação da regressão da SWIR2 contra a iluminação numa vizinhança
    esparsa de 3 km, o núcleo que encolhe por sqrt(2) até 100 m, dos pixels inclinados e do mesmo índice SWIR +-0,025),
    nunca menor que o teórico e no máximo 6,5535, e um passa-baixa 3x3.
  - **A reamostragem do DEM no FORCE** (fora do core: as funções recebem o DEM na grade da cena):
    `warp_from_disc_to_known_brick` do `brick_io-cl.cpp`, o `GDALWarpOperation` do GDAL para um dataset MEM
    `Float32`, com `DEM_RESAMPLING` (`NN`, `BL` (o padrão), `CC`: vizinho mais próximo, bilinear, cúbica), o
    transformador preciso (`GDALCreateGenImgProjTransformer`, limite de erro 0), `DEM_NODATA` (padrão -32767) como
    nodata de origem e de destino e `INIT_DEST`, `NUM_THREADS` as threads da execução. O Zeit já tem o port do
    kernel de warp do GDAL (`zeit_core::warp`, do GDAL 3.12; o env do FORCE usa o 3.9.3): a API pública deve
    chamá-lo assim (bilinear por padrão, com o nodata).
  - **Igual ao C, bit a bit, em 11.620.508 valores:** 14 cenas sintéticas contra o `topo-ll.c` do FORCE como está
    (o harness `force_topo/`, sem GSL nem GDAL; o warp do GDAL é um shim que entrega o mesmo DEM): DEM plano (sem
    arquivo e de zeros), rampa, cone, vale, montanhas de senoides com ruído em 5, 10, 20, 30 e 250 m, buracos e
    moldura sem dado, oceano de 0 m com a costa sem dado, QAI com pixels "off" e flags já postas, nada ligado, DEM
    acima de 9 km e abaixo de -500 m (o FORCE falha, os dois igualmente), células grossas de 3 km e menores, sol que
    muda na grade; cada campo do `top_t` (DEM classificado, slope, aspect, iluminação, sky), o QAI depois, as
    estatísticas do `atc.dem` (em ulps de `float`), o C-factor (numa cena de 900x810 com 698 mil pixels > 0), a
    elevação média de cada célula grossa e o código de retorno: 0 diferenças. Os `atan`, `atan2`, `sqrt`, `cos` e
    `sin` da libm do Windows (UCRT) e da glibc 2.39 deram os mesmos bits em todos os valores.
  - **Desvios:** (1) o OpenMP: todos os laços escrevem só o próprio pixel, menos a soma da elevação média do
    `stats_topography` (`reduction(+: sum, num)` de doubles: os últimos bits de `atc.dem.avg` podem depender do
    número de threads; o mínimo e o máximo não); o port soma na ordem dos pixels, o FORCE com uma thread (na cena
    grande, 4 threads deram o mesmo `avg`). (2) Onde o C imprime e devolve `FAILURE`/`NULL`, o Rust devolve um
    `TopoError`; grades com menos de 3 linhas ou colunas e resolução não positiva também são erro (o C lê fora do
    vetor). (3) Os blocos `FORCE_DEBUG` e `FORCE_CLOCK` e o `cite_me` não foram portados. (4) A `free_brick` do
    harness não libera (ele despeja os bricks depois).
  - **Falta (e o que o `atmo-ll.c` precisa):** `allocate_atc`/`atc_get_band_reshaped` e o resto do `atc-ll.c`; o
    `atmo-ll.c` (2.126 linhas) lê do `Atc` o `xy_Tsw`, `xy_Tvw` e `xyz_*` (`rho_p`, `tss`, `tsd`, `T`, `s`,
    `F`...), `xy_dem` (via `average_elevation_cell(g, atc->xy_dem, TOP->dem, QAI)`), `dem.{min,step}`, e do
    `Top` o `dem` classificado, `exp`, `ill`, `sky` e o `c` (o `cfactor_topography` devolve o brick do C-factor).
- **23g, sexta parte (a atmosfera por célula):** o `atc-ll.c` inteiro, o resto do `sunview-ll.c` e, do
  `atmo-ll.c`, as funções antes da reflectância do FORCE 3.11.00 (David Frantz, GPL-3.0-or-later), em
  `rust/zeit-core/src/{atc,meta,sunview,atmo}.rs`. `atc.rs`: o `Atc` agora tem todos os campos do `atc_t`
  (`nx`, `ny`, `nc`, `res`, `nodata`, `view`, `lwvl2`, `cc`, `od`, `mod_`, `Hr`, o `tthg` completo (`g1`, `g2`, `alpha`,
  `hg[6]`, `sob`), `Fr`, `Fa`, `km`; os bricks `xy_Tvw`, `xy_Tsw`, `xy_psi` e as famílias `xyz_od`, `xyz_mod`,
  `xyz_aod`, `xyz_Hr`, `xyz_Ha`, `xyz_Ts`, `xyz_Tv`, `xyz_tvd`, `xyz_tvs`, `xyz_F`, `xyz_Tg`, além das que já
  havia) e `Atc::allocate(&Dn, &Meta)` faz o `allocate_atc`: o `init_atc` com os valores iniciais do C (os
  parâmetros que os estágios seguintes preenchem valem -9999; o `tthg`, o `km`, `Fr`, `Fa`, `wvl`, `lwvl`, `lwvl2` e
  `E0` são calculados), o `init_atc_xy` (grade de 5000 m com `ceil(largura/5000)` células, erro se passa de
  `USHRT_MAX`) e o `init_atc_xyz` (256 bricks por família); os domínios das bandas são copiados como o `copy_brick`
  copia: banda a banda se os bricks têm o mesmo número de bandas, da banda 0 em todas senão. Os `free_*` são o
  drop. `Atc::zeros` continua (testes). `sob` virou `tthg.sob` (`aod.rs`, `zeit-py/src/aod.rs`: só o nome).
  `meta.rs`: só os campos do `meta_t` que esses arquivos leem (`Cal.rsr_band`; `S2Meta`: `nodata`, `vzen`, `vazi`,
  `nx`, `ny`); a leitura dos arquivos (`meta-ll.c`) vem depois. `sunview.rs`: `sun_target_view`, `viewgeo` e
  `view_angle` (`localtime2gmt` e `standard_sunzenith` já estavam no `radtran.rs`). `atmo.rs`:
  `interpolation_weights`, `interpolate_coarse`, `atmo_angledep`, `atmo_elevdep` e `apply_aoi`. O `qai.rs` ganhou
  `set_lowsun`, `set_aerosol` e os getters. O `topo.rs` ganhou `average_elevation_value` (o valor que a
  `average_elevation_cell` guarda, sem escrever; ela o chama, mesmo resultado). A ligação mínima é
  `zeit._core.atmo.scene` (sem API pública); testes em `tests/test_atmo.py` e 11 no Rust.
  - **Igual ao C, bit a bit, em 81.850.920 valores** (13 cenas sintéticas, `force_atmo.py`, contra o `atc-ll.c` e o
    `sunview-ll.c` do FORCE como estão e as funções do `atmo-ll.c` copiadas sem mudança; 0 diferenças, 0 a 1 ulp):
    Landsat a 100 e 30 m (a linha do nadir ajustada à faixa inclinada do QAI), no norte, no sul e a oeste (o modelo de
    ozônio), com o sol abaixo do horizonte (293.400 pixels com a flag de sol baixo), grades com mais colunas que
    linhas e com mais linhas que colunas, uma célula só; Sentinel-2 a 10, 20 e 60 m com as grades de ângulos de visada
    com células sem dado (que ligam o "off" nos pixels), até um tile inteiro (22 x 22 células, 13 bandas), com e sem
    mapa de AOD (a flag de aerossol 3 sem mapa, 2 acima de 0,6, 1 interpolado), com e sem o peso ambiental e o
    espalhamento múltiplo. Cada campo do `atc` depois do `allocate_atc` (os escalares, as bandas, os 50 bricks:
    bandas, tamanho, resolução, nodata e domínio), `xy_sun` e `xy_view` (as oito bandas), `cosszen`, `cosvzen`,
    `view`, o QAI depois de cada estágio, tudo o que o `atmo_angledep` e o `atmo_elevdep` escrevem (os 256 níveis de
    elevação de 15 famílias), os pesos de interpolação e o valor interpolado em cerca de 1.500 pixels por cena
    (bordas, cantos, centros das células, células sem dado) e o `apply_aoi` com e sem AOI. Os `exp`, `log`, `sin`,
    `cos`, `tan`, `acos` e `atan2` da libm do Windows (UCRT) e da glibc 2.39 deram os mesmos bits em todos. Com 4
    threads o Zeit dá os mesmos campos que com 1. Os `force_gas.py` (7.076.598 valores), `force_aod.py`
    (`compile_aod`, 51.690) e `force_topo.py` (11.620.508) foram rodados de novo com o `Atc` novo: as mesmas
    contagens, 0 diferenças.
  - **Desvios:** (1) o sol: o `sunpos` é o `radtran::sunpos` (o `solpos.rs`, feito em sala limpa); o `sun-cl.c` não
    foi aberto. No harness o `sunpos` é uma tabela com os valores que o Zeit dá para cada célula grossa, achados
    pela latitude e longitude exatas: os dois lados têm o mesmo sol, que não é o do FORCE bit a bit. (2) A
    geografia: o `get_brick_geo` (GDAL) vira o `SceneGeo` (canto superior esquerdo do mapa, a data da banda 0 e a
    função mapa -> lon/lat); a coordenada de uma célula é a do seu canto superior esquerdo, como a do FORCE (sem meio
    pixel). No harness o warp é um mapa afim, o mesmo nos dois lados. (3) O `brdf_factor` (`brdf-ll.c`, não portado)
    é um argumento do `atmo_angledep` (`BrdfFn`: preenche o fator das bandas de uma célula); sem ele o fator é 1 em
    todas as bandas, o que o `brdf_factor` do FORCE faz onde não corrige; o harness faz o mesmo. (4) O laço do
    `atmo_angledep` e do `atmo_elevdep`: o FORCE chama o número de colunas da grade grossa de `ne` e o de linhas de
    `nf`, percorre `e < ne`, `f < nf` e usa a célula `g = e*nf+f`; cada célula é visitada uma vez, mas em grades com
    mais colunas que linhas o `atmo_angledep` pega as coordenadas (do ozônio) da célula (coluna `f`, linha `e`) para
    a `g`, que não é essa. O port faz o mesmo (o harness confere em grades largas e altas). (5) O OpenMP: cada célula
    escreve só os próprios valores, o resultado não depende do número de threads; os laços do Rust são laços do
    rayon sobre as células (`n_jobs`). (6) O `get_brick_range` sem célula válida devolve `LONG_MAX` e `LONG_MIN` (64
    bits) como floats, como o C do Linux. (7) Os blocos `FORCE_DEBUG`, `FORCE_CLOCK` e o ramo `ACIX2` do `viewgeo` (e
    o `pl2`, que só ele lê) não foram portados; o `Tw_lut` do `atc_t` é o `gas::WvLut` na mão de quem chama (nada do
    `atmo-ll.c` o lê); o `Atc` guarda `f32` em todos os bricks (o C usa `small` em `xy_interp` e `int` em `xy_dem`).
    (8) Onde o C imprime e devolve `FAILURE` ou sai, o Rust devolve um `AtmoError`.
  - **O que a sétima parte precisa** (`surface_reflectance`, `background_reflectance`, `compile_l2_*`,
    `compile_level2` e `radiometric_correction`): a `surface_reflectance` lê `xyz_T`, `xyz_Ts`, `xyz_tss`, `xyz_tsd`,
    `xyz_tvs`, `xyz_tvd`, `xyz_s`, `xyz_rho_p` (e `xyz_tss`/`xyz_tsd` da SWIR2), `xy_Tg`, `xy_Tso`, `xy_Tvo`,
    `xy_brdf`, `xy_view`/`xy_sun` (ZEN, o nodata do `xy_view`) e `Atc.E0` (todos feitos, junto com
    `interpolation_weights` e `interpolate_coarse`), o `Top` (`dem`, `ill`, `sky`, `c`), o TOA, o `Tg_` do
    `gas_transmittance` (feito) e o fundo da `background_reflectance`; no `qai.rs` faltam `set_subzero` e
    `set_saturation` (o `get_cloud` existe) e o parâmetro `erase_cloud`. A `background_reflectance` lê `xyz_rho_p`,
    `xyz_T`, `xyz_s`, `xyz_F`, `xy_Tg` (feitos) e faz três anéis de média móvel exponencial (0,25, 1 e 4,5 km). O
    `compile_l2_boa` não chama o BRDF: o BRDF entra no `atmo_angledep`, que chama `brdf_factor(xy_sun, xy_view,
    xy_brdf, g)` (do `brdf-ll.c`, que não pode ser portado), e na `surface_reflectance`, que interpola o `xy_brdf`
    (`if (pl2->dobrdf) brdf = interpolate_coarse(weights, xy_brdf)`) e multiplica a reflectância por ele. O Zeit
    tem o `nbar` refeito pelos artigos de Roy: ele entra pelo `BrdfFn` do `atmo_angledep` (o fator por banda e
    célula, com o sol padronizado `radtran::standard_sunzenith`), sem tocar o resto. Os `compile_l2_*` (qai, boa,
    dst, ovv, vzn, hot, aod, wvp) empacotam os bricks de saída (nomes, domínios, reprojeção com
    `warp_from_brick_to_unknown_brick`, que depende do cubo); só o `compile_l2_boa`, o `compile_l2_aod`, o
    `compile_l2_vzn` e o `compile_l2_wvp` leem o `Atc`.
- **23g, sétima parte (reflectância de superfície e produtos):** o resto do `atmo-ll.c` do FORCE 3.11.00 (David
  Frantz, GPL-3.0-or-later) em `rust/zeit-core/src/l2.rs`: `surface_reflectance`, `background_reflectance`,
  `compile_l2_boa`, `compile_l2_qai`, `compile_l2_dst` (com o `cloud_distance` do `cloud-ll.c`, que usa o
  `dist_transform` já portado), `compile_l2_vzn` (as células sem dado preenchidas pelo IDW do GDAL de
  `gdal_grid.rs`), `compile_l2_hot`, `compile_l2_aod`, `compile_l2_wvp`, `compile_level2` e
  `radiometric_correction`. O `qai.rs` ganhou `snow`, `subzero`, `saturation`, `set_subzero` e `set_saturation`; o
  `L2Params` (em `atmo.rs`, agora com `Default`) ganhou `doatmo`, `dotopo`, `dobrdf`, `erase_cloud`, `doaod`, `odst`,
  `ovzn`, `ohot`, `oaod` e `owvp`; `L2Options` leva o diretório de AOD e a origem do vapor d'água. A ligação mínima
  é `zeit._core.atmo.level2` (sem API pública; `zeit.atmospheric_correction` é a oitava parte); testes em
  `tests/test_atmo.py` (3) e 6 no Rust (`l2`, `qai`, `radtran`).
  - **A ordem do `radiometric_correction`** (a do FORCE; o `force-l2ps.c` já fez `allocate_atc`, `sun_target_view`,
    a conversão para TOA, `compile_topography` e a detecção de nuvem): com `doatmo`, `atc->mod[b]` pelo comprimento de
    onda e `atc->Hr`; o vapor d'água (Landsat: `water_vapor_from_lut`, um valor negativo é erro; Sentinel-2: 0 até o
    `water_vapor`); `atmo_angledep`; `compile_aod`; `atmo_elevdep`; no Sentinel-2 a LUT de transmitância e o
    `water_vapor`; com `dotopo` o `cfactor_topography`. Depois o `apply_aoi` e o `compile_level2`: HOT e AOD (leem o
    TOA e o QAI como estão), o BOA (por banda, na ordem BLUE, GREEN, RED, REDEDGE1-3, BROADNIR, NIR, SWIR1, SWIR2: a
    transmitância de gás (Sentinel-2), a reflectância de fundo (`doenv`), a de superfície; o QAI ganha subzero,
    saturação e `off` pelo caminho, então um pixel que a banda verde põe `off` é `off` nas seguintes), o WVP (depois do
    BOA), o QAI (os `off` viram 1) e com ele o DST e o VZN. O AOD sai antes do BOA e o WVP de Landsat depois: o pixel
    que o BOA põe `off` fica com AOD e sem WVP.
  - **Igual ao C, bit a bit, em 139.889.050 valores** (13 cenas sintéticas, `force_l2.py`; 0 diferenças, nenhuma a 1
    ulp): o `atc` depois da correção (696 escalares e valores por banda, os 18 bricks da grade grossa, 15 famílias de
    256 bricks), o QAI final (6.785.608 pixels), o BOA de cada banda (55.636.080 valores), o DST, VZN, HOT, AOD e WVP
    (5.345.608 pixels cada), os mapas de transmitância de gás (25.893.504) e as listas de produtos com domínios e
    comprimentos de onda. Landsat a 30 e 100 m e Sentinel-2 a 10, 20 e 60 m até um tile de 1200 x 1200 com 13 bandas,
    TOA do transfer radiativo para solo, lagos (a biblioteca de água do FORCE), vegetação escura, nuvem (opaca, incerta,
    cirrus), sombra e neve, DEM com relevo e oceano, com `doatmo`, `dotopo`, `doenv`, `domulti`, `dobrdf`,
    `erase_cloud` e `doaod` ligados e desligados, AOI, com e sem mapa de AOD (a flag de aerossol 1, 2 e 3 aparece),
    sol baixo. O lado C é o `radiometric_correction` do FORCE como está: o `main.c` do `force_l2/` é compilado contra
    os cabeçalhos do FORCE e ligado aos objetos que o `make` do FORCE gerou para o `force-l2ps`, com o GSL 2.7 estático
    (CBLAS de referência) e o GDAL 3.9.3, uma thread OpenMP. Com 4 threads o Zeit dá os mesmos produtos que com 1. Os
    `force_atmo.py` (81.850.920), `force_topo.py` (11.620.508), `force_aod.py` (`compile_aod`, 51.690) e `force_gas.py`
    (7.076.598) foram rodados de novo: as mesmas contagens, 0 diferenças.
  - **Desvios:** (1) o sol, a projeção, a leitura do DEM e o `brdf_factor` são os da sexta parte e valem nos dois
    lados (o `brdf_factor` do harness é uma função do zênite de visada e da banda, em float, que o Zeit reproduz pelo
    `BrdfFn`; com `dobrdf` a reflectância de superfície multiplica pelo fator interpolado). A detecção de nuvem não é
    do FORCE nem do Zeit: o QAI de entrada traz as flags. (2) O `compile_l2_ovv` (o quicklook) não foi portado. (3)
    **O que o FORCE faz com o datacube** e aqui não está: com `doreproj`, `warp_from_brick_to_unknown_brick(dotile,
    resample, nthread, brick, cube)` leva cada produto para a grade do cubo (o BOA, DST, VZN, HOT, AOD e WVP com o
    `resample` do parâmetro; o QAI com vizinho mais próximo, antes de normalizar o `off`), e no VZN a grade grossa de
    ângulos de visada também é reprojetada (a resolução do cubo é trocada pela da grade grossa durante a chamada) antes
    do IDW e da interpolação para os pixels do QAI já reprojetado. Aqui os produtos ficam na grade da cena e o VZN é
    interpolado nela; a grade de saída é decisão da API pública. Os nomes, o formato e os metadados que os `compile_l2_*`
    põem nos bricks também não vêm: as escalas são `SCALE_BOA` (10000), `SCALE_VZN` (100), `SCALE_AOD` e `SCALE_WVP`
    (1000), o `nodata` é -9999 (1 no QAI) e o AOD é o da banda verde (o comprimento de onda dela). (4) A `surface_reflectance`
    interpola `tss_sw2` e `tsd_sw2` de `xyz_tss[z]` e `xyz_tsd[z]` da própria banda, não da SWIR2 (os arrays que o C
    prepara para a SWIR2 não são usados): `f0 = f`. O port faz o mesmo. (5) Os `short` dos produtos são convertidos como
    o gcc faz no x86-64 (`cvttsd2si` e os 16 bits baixos: `c_short`), inclusive fora do intervalo e NaN. (6) A passada
    vertical da reflectância de fundo é sequencial em linhas (as colunas são independentes: a mesma aritmética, na mesma
    ordem); o resto são laços do rayon sobre linhas e o resultado não depende de `n_jobs`. (7) Duas coisas que a
    comparação achou: com o sol abaixo do horizonte (cosseno do zênite negativo) o `wvp_transmitt` do C dá NaN (soma a
    tabela inteira de 1.991 comprimentos de onda e o `pow` de base negativa fora da janela da banda envenena a soma);
    o port somava só a janela e dava um número finito; agora soma a tabela inteira onde a massa de ar não é positiva e
    finita (o mesmo NaN; o `ozone_transmitt` igual). E o `gas_transmittance` e o `water_vapor` do FORCE, numa imagem
    Sentinel-2 cuja largura não é múltiplo de 6, escrevem e leem 6 pixels além do fim de cada linha, nas duas primeiras
    colunas da linha seguinte (e além do array nas últimas linhas, o que derrubou o harness): uma imagem Sentinel-2 real
    tem múltiplo de 6 pixels (1830, 5490, 10980), o port continua cortando os blocos na borda e as cenas são múltiplos
    de 6. (8) Como o `parse_param_lower`, sem `doatmo` ficam desligados `doaod`, `dobrdf`, `dotopo` e `doenv` (com
    `dotopo` e sem atmosfera o FORCE desreferencia o C-factor que nunca calculou). Com `doaod` falso o FORCE exige
    `DIR_AOD`; a cena de fallback do harness usa `NULL` (o fallback global), que a função aceita.
  - **O que a oitava parte precisa** (leitura do L1C e metadados do `meta-ll.c`, a API `zeit.atmospheric_correction`,
    o BRDF pelo `nbar` e a grade de saída): (a) o `parse_metadata` (MTL do Landsat, XML do Sentinel-2: as grades de
    ângulo `vzen`/`vazi`, a banda da tabela RSR de cada banda, `cal`, o `nodata`, a data e o fuso) e o `read_level1`,
    `convert_level1` (DN para TOA, o `short` do TOA) e `bounds_level1` (o QAI inicial: nodata e saturação), que
    alimentam o `Toa`, o `Meta` e o QAI; o `Atc::allocate` já recebe o `Dn`. (b) A projeção: o `SceneGeo::to_geo` deve
    ser a função mapa -> lon/lat do GDAL da projeção da cena (o harness usa um mapa afim). (c) O DEM: o
    `compile_topography` recebe o DEM já na grade da cena (o FORCE o reprojeta com `GDALWarpOperation`, bilinear por
    padrão, `DEM_NODATA` nos dois lados); com `dotopo` o FORCE exige um arquivo de DEM. (d) A detecção de nuvem
    (`cloud-ll.c`, não portada; as flags de nuvem, sombra, neve e água entram no QAI antes do `radiometric_correction`,
    e o AOD usa água, sombra e nuvem). (e) O BRDF: o `BrdfFn` do `atmo_angledep` recebe o `Atc` e a célula e preenche o
    fator por banda; o `nbar` do Zeit entra aí, com o sol padronizado de `radtran::standard_sunzenith` e o QAI/zênite
    da célula. (f) A grade de saída: o cubo (`cube_t`, tiles, `resample`, vizinho mais próximo para o QAI) e a
    reprojeção do VZN descrita acima; a unidade de cada produto e os metadados. (g) A API: `n_jobs`, as unidades (`L2Params`
    com os defaults do FORCE), as imagens Sentinel-2 que não são múltiplo de 6, o `Dn` do `allocate_atc` e a mensagem
    que o `compile_aod` imprime ("AOD: ... # of targets: ..."), que o port não imprime.
- **Janus:** o `zeit-core` foi para o `7c01978` sem mudar nada do que o Janus já chamava. As
  ferramentas pedem duas coisas novas no Janus:
  - saídas cujas bandas a ferramenta decide (a grade nova, os anos, as janelas);
  - um parâmetro de múltipla escolha (as métricas).

  As oito ferramentas do TSA saíram no Janus 1.16.0 (2026-11-06), com o "Copy Python" de cada
  uma; o Zeit 3.1.0 saiu no mesmo dia com tudo da 23a à 23d.

### O que falta (em 2026-11-06; atualizado em 2026-11-07)

- ~~**Janus, J4:** o Tasseled Cap e o ajuste espectral como ferramentas~~: feito no Janus
  271b45c, com o `zeit-core` no `f20ff43`. O sensor de cada data vem do STAC (plataforma ou item
  que o VRT registra) ou do nome do arquivo (`janus_zeit::sensors`); uma data sem sensor é um
  erro que a nomeia. Iguais ao Zeit bit a bit. O stash "J4 WIP" do Janus ficou para apagar
  (`git stash drop`): o conteúdo está no 271b45c.
- ~~**Janus:** o NBAR e o ImproPhe~~: feitos no Janus. NBAR (26971a8) com os ângulos de bandas
  da série; com os do Sentinel-2 (bee30a0), lidos do `MTD_TL.xml` de cada data por um port do
  `zeit.sentinel2_angles` em Rust (igual ao Zeit a 4e-5° nos dois grânulos do 23LKC); a janela do
  STAC grava o href do `granule-metadata` de cada data no VRT. ImproPhe (c1681e9), a série grossa
  escolhida entre as abertas, igual ao `zeit.improphe` bit a bit. Falta conferir o href real do
  `granule_metadata` do Earth Search (sem rede nos testes).
- ~~A janela de Time series analysis no Janus~~: feita (fase 56 do Janus, 338b683 a 9709d2f),
  menos as capturas e a página no site, que esperam o redesenho do site (branch `site-redesign`).
- ~~**Zeit:** o merge de 20 m para 10 m do Sentinel-2~~: feito, `zeit.sentinel2_resmerge`
  (`resolution_merge_1` e `_2` do `resmerge-ll.c`; o STARFM fica de fora). Igual ao FORCE em todos
  os valores com `force=True`, por um harness em C com as funções do FORCE, já que o merge só
  roda dentro do `force-l2ps`. Falta uma ferramenta no Janus, se couber na janela de ARD.
- ~~**Zeit:** 23e: a correção topográfica, a paralaxe e o buffer de nuvem~~: feito,
  `zeit.topographic_correction` (C e SCS+C; o C-factor do FORCE espera a 23g),
  `zeit.parallax_clouds`, `zeit.cloud_displacement_index` e `zeit.buffer_mask` (o passo da
  paralaxe do Frantz e o buffer, iguais ao FORCE em todos os valores; as entradas do Fmask são
  entradas). Faltam ferramentas no Janus para elas.
- ~~**Zeit:** 23f: o coregistro~~: feito, `zeit.coregister` (o `COREG` do AROSICS, igual a ele
  no inteiro, na janela, na confiabilidade e no SSIM e a 2e-7 pixel no subpixel) e
  `zeit.coregister_local` (o `COREG_LOCAL`: a grade de pontos, a filtragem por confiabilidade, SSIM e
  RANSAC, com o RANSAC do scikit-image e o `default_rng` do numpy reproduzidos, e a deformação por
  GCPs do GDAL; igual ao AROSICS nos pontos, nas janelas e nas flags com `arosics_compat=True`, que
  reproduz um bug do AROSICS 1.14.0 na atribuição das flags do RANSAC). Falta a ferramenta no
  Janus, com os vetores de deslocamento como camada.
- **Zeit:** 23g (correção atmosférica), como nas Etapas acima.
- **Zeit, depois da 23g (decidido em 2026-11-07): o que falta para ir do L1 ao ARD como o
  FORCE.** O usuário quer, por ora, só as funções do FORCE: nada de 6S (licença sem declaração
  aberta, e o ganho é pequeno, já que o que pesa é a AOD) nem de outros métodos. A ordem:
  - **23h, a máscara de nuvem do FORCE sobre o L1 (`cloud-ll.c`).** É a lacuna maior: o
    `qa_mask` lê as máscaras dos produtos L2 (SCL, `QA_PIXEL`) e o `tmask` é multitemporal,
    mas o L1C não traz SCL, e sem nuvem por cena a correção não dá ARD utilizável (o FORCE
    também usa a máscara para escolher os alvos escuros). O `cloud-ll.c` é a adaptação do Fmask
    pelo Frantz. O GERSL/Fmask atual é MIT; antes do port, confirmar que isso vale para a versão
    que o FORCE adaptou (Zhu & Woodcock 2012; Zhu et al. 2015). Junto, a QAI completa do FORCE
    e os produtos auxiliares que saem quase de graça: a distância à nuvem (DST, que o BAP usa),
    o HOT e os mapas de AOD e de vapor.

    **Feito em 2026-11-08, por outro caminho.** O `cloud-ll.c` não foi portado nem aberto: o cabeçalho dele o declara
    um Fmask 2012-2015 modificado, e o arquivo do Google Code marca esse projeto como `gpl2`, sem "ou posterior"; o
    MIT do GERSL só cobre o Fmask 4 e o 5. No lugar, `rust/zeit-core/src/fmask/` é um port direto do Fmask 4.7
    (GERSL/Fmask4, e32f5bd), rota Sentinel-2 a 20 m: igual aos `.m` originais rodando no GNU Octave 11.3 em 313
    comparações e 87.558.333 valores, em cenas sintéticas (`benchmarks/vs_originals/fmask4_run.py`). Não há MATLAB
    aqui: `strel('disk',10)` e `single(0.1)==0.1` seguem sem confirmação nele. `compat=false` (padrão) corrige três
    estranhezas do original e `compat=true` as reproduz. No QAI o buffer de nuvem é de 300 m, como no FORCE, e cirrus
    nunca é marcado. Por enquanto só no núcleo (`zeit._core.fmask*`), sem função pública nem validação em cena real.

  - **23i, a cadeia L1C → ARD do Sentinel-2:** uma função (`zeit.level2`, nome a decidir) que
    faça o que o `force-l2ps` faz, nesta ordem:
    - ler o L1C pelo Earth Search e os metadados (`MTD_MSIL1C.xml`, o offset radiométrico da
      baseline 04.00, e os ângulos do `MTD_TL.xml` pelo `sentinel2_angles`);
    - buscar o MDE (Copernicus GLO-30 pelo STAC);
    - a nuvem (23h), a atmosfera e a topografia (23g), o BRDF (`nbar`), o merge de 20 m
      (`sentinel2_resmerge`) e, se pedido, o coregistro (`coregister`);
    - gravar a reflectância com a QAI.

    A comparação é contra o `force-l2ps` nas mesmas cenas e contra o L2A da ESA como
    referência independente. No Janus: a ferramenta que leva uma pasta de L1 a ARD.

    **Começou em 2026-11-08.** O leitor do L1C (`rust/zeit-core/src/s2l1c.rs`, a oitava parte da 23g) é igual ao FORCE
    em 295.724.368 valores (`benchmarks/vs_originals/force_l1.py`).

    **Validada em cena real em 2026-11-09.** Em 23LKC, com as bandeiras de nuvem, o sol, a geografia e o
    fator BRDF do FORCE (`force_l2ps_real.py --modes dump`), todos os produtos são iguais ao `force-l2ps` em todos os pixels
    (2023 sem e com BRDF, baseline 05.09; 2021 sem BRDF, baseline 03.01). O que muda para o usuário é o sol (`solpos.rs`, em sala
    limpa, 0,0105°) e o fator BRDF (`brdf.rs`, a até 1e-4 do de FORCE; o `brdf-ll.c` segue fechado). O Fmask do Zeit concorda
    com o FORCE em 98,1 % em nuvem ou sombra (IoU 0,91). Contra o L2A da ESA (`level2_esa.py`), Zeit e FORCE ficam à mesma
    distância; o SWIR do L2A fica 165 a 242 unidades (x 10000) acima dos dois, o que não foi conferido na literatura. O
    `cloud_distance` foi reescrito em sala limpa (`cloud_dist.rs`), igual ao FORCE nas cenas reais e sintéticas; a imagem sem
    nenhum alvo dá 32767 e não foi comparada.

    **Saiu no Zeit 3.4.0 (2026-11-09):** `zeit.level2(safe, dem=...)`, numa pasta `.SAFE` local, com o Fmask do Zeit por padrão;
    devolve um `xr.Dataset` com `boa`, `qai`, `dst`, `vzn`, `hot`, `aod` e `wvp`. O motor é `_level2_arrays`, em `zeit/_level2.py`.
    A cadeia completa levou cerca de 145 s, contra 197 s do `force-l2ps`, com 8 threads e a máquina não dedicada.

    **Busca e download (2026-11-09):** `zeit.find_l1c` (Earth Search), `zeit.download_l1c` e `zeit.download_dem` (GLO-30), em
    `zeit/_s2fetch.py`; `zeit.level2` aceita o nome do produto e `dem="glo30"`. O L1C é achado no Earth Search e baixado do bucket
    público `gcp-public-data-sentinel-2`, porque os assets do Earth Search apontam para um S3 sem o `MTD_MSIL1C.xml` e sem o nome do
    granule. Na cena de 2023 de 23LKC: os 15 arquivos (672 MB) batem em tamanho e MD5 com os da `.SAFE` local; o mosaico é igual ao
    `cop_glo30_23LKC.tif` nos 120.560.400 pixels da grade do `dem_on_grid`; e `zeit.level2(nome, dem="glo30")` levou 278 s com o
    download e fica a viés de 0,54 e |d| médio de 0,93 do `force-l2ps` no azul (x 10000, céu limpo), a mesma distância já medida.

    **O que falta na 23i:**
    - ~~pôr na cadeia o merge de 20 m e o coregistro~~: feito em 2026-11-09, `level2(merge=, reference=)`, sobre o TOA, por um gancho
      em `level2_scene`, depois das bandeiras e antes da correção, como no `force-l2ps` (primeiro o coregistro, depois o merge). Ainda
      sem release. Na 23LKC de 2023, com as entradas do FORCE, o ImproPhe difere em 9 a 70 pixels do `boa` por banda (de 1 a 3) e a
      regressão, contra o FORCE com 1 thread, em 196 a 271 pixels das 6 bandas mescladas (de 2 a 12); a causa desses resíduos não foi
      investigada. A regressão do FORCE com várias threads não é determinística. Deslocamento imposto de +2,5 e -1,5 px, recuperado
      como +2,47 e -1,47. **Conferido em 2026-11-14:** a comparação repetida (`force_l2ps_real.py --modes dump --merge improphe` e
      `--merge regression --force-dir force_out_2023_merge_regression_1t --flags-from-force`) deu os mesmos números, pixel a pixel. O
      pico de memória de `zeit.level2` na cena inteira (23LKC, 8 threads, Fmask do Zeit, DEM local), medido pelo `peak_wset` do
      processo: 21,6 GiB sem merge, 28,7 GiB com ImproPhe ou regressão (146, 158 e 332 s); o script de comparação, que guarda também
      as saídas do FORCE, chega a 40 GiB. Está na documentação;
    - no Janus, a ferramenta que leva uma pasta de L1 a ARD. O `zeit-core` fixado lá é o f20ff43 (Zeit 3.1.0), sem `l2scene`, `s2l1c`,
      `fmask`, `cloud_dist`, `solpos`, `l2`, `atmo`, `aod`, `gas`, `radtran`, `topo`, `qai` e `parallax`: o primeiro passo é subir esse
      rev. O Janus já tem o leitor por janela (GDAL), o PROJ, os ângulos (`s2angles.rs`, pedir `B8A`) e um warp, mas falta o objeto de
      cena L1C e o `Mean_Sun_Angle`.

    **A verificar:**
    - o viés do SWIR contra o L2A (165 a 242 unidades, x 10000, nos dois lados) não foi conferido na literatura;
    - o DST de uma imagem sem nenhum alvo (32767) nunca foi comparado com o FORCE;
    - na água, em 2023, o Zeit fica 0,5 a 1,1 unidade mais negativo que o FORCE contra o L2A; a hipótese é o Fmask
      diferente, que escolhe outros alvos de AOD, e não foi testada;
    - em 2021, com o sol do Zeit, há máximos de até 988 (SWIR1) com média de 0,13; a hipótese é a iluminação rasante, muito
      sensível a 0,01° de sol, e não foi confirmada;
    - contra o SCL da ESA, em 2023, o Fmask do Zeit e o QAI do FORCE dão 91,28 % de concordância e IoU de 0,58 em nuvem ou
      sombra, e marcam cerca de 20 % contra 13 % do SCL, com o anel de 300 m incluído.

    **Decisões de licença do usuário (2026-11-09):** o `cloud_distance` foi reescrito em sala limpa; o `parallax.rs` fica como
    está (o passo é do próprio Frantz); as versões v3.2.2 e v3.3.0, que têm o trecho antigo, seguem publicadas sem nota. O
    `brdf-ll.c` e o `cloud-ll.c` continuam fechados, e o resíduo do fator BRDF (até 1e-4) fica aceito.

    **Para repetir a validação:** um `force-l2ps` custa cerca de 3 min 20 s com 8 threads, e um `l2ps_dump` cerca de 3 min. As
    saídas ficam em `data_force_l2_real` (`force_out_*`, `l2ps_dump_*.bin`, `tif\`, `l2a\`), fora do repositório. O GDAL do FORCE
    não lê JPEG 2000, daí as cópias do `safe_to_tiff.py`. O modo `c` do `force_l2ps_real.py` não serve de referência: o harness acha
    978 alvos e o `force-l2ps` real, 1013.

  - **Depois, só se houver demanda: o Landsat L1.** Faltam:
    - o leitor do MTL;
    - as bandas térmicas, que o Fmask usa;
    - o vapor pela LUT do MODIS (`force-lut-modis`, que pede login no Earthdata), porque o
      Landsat não tem banda de vapor;
    - o acesso, que pede login no USGS.

    Pesa menos que o Sentinel-2: o L2 do Landsat C2 já está no STAC, e os ajustes do Zeit valem
    sobre ele.
  - **O STARFM, feito em 2026-11-14 (decisão de licença do usuário):** port direto do `starfm()` e do
    `resolution_merge_3()` do `resmerge-ll.c` (`rust/zeit-core/src/starfm.rs`), com o copyright do Frantz e o texto do
    USDA-ARS (linhas 23-38: liberado ao público "for further development", sem direitos reservados sobre adaptações; Feng
    Gao é do ARS) no cabeçalho e no `THIRD_PARTY_NOTICES.md`. Exceção consciente à regra "nunca código sem licença", pedida
    pelo usuário. Entra como `sentinel2_resmerge(method="starfm")`, `level2(merge="starfm")` e `zeit.starfm(fine, coarse,
    radius=, target=)` para a fusão temporal genérica (`radius` obrigatório: sem fonte citável para a janela de Gao et al.
    2006, e o r=1 do FORCE só serve ao 20 -> 10 m).
    - Contra as funções do FORCE num harness em C: o merge igual em todos os valores com `force=True` (1.500.000 em
      500 x 500, 540.000 em 300 x 300); o `starfm()` direto, com 1 a 3 pares, raios 1, 5 e 12 e outros `nclass`/incertezas
      (o FORCE fixa dois pares, `nclass` 40 e 0,002; o harness troca só essas linhas por globais), igual em 592.775 valores.
    - Bug do FORCE no `resolution_merge_3`: a média dos blocos 2 x 2 testa o "off" do pixel errado (o contador sobe por
      bloco); `force=True` o reproduz, `force=False` o corrige (1,2 a 1,6 DN em média, até ~620). Nem o FORCE nem o Zeit
      olham nuvem e sombra nesse método.
    - Limites do `zeit.starfm`: um `off` só por alvo e banda (um NaN em qualquer par tira o pixel de todos os pares); tudo
      em memória (um cubo dask é computado; áreas grandes por tiles, com margem de `radius`).
    - **Conferido numa cena real em 2026-11-14:** `force-l2ps` com `RES_MERGE = STARFM` (NTHREAD 8, 318 s) contra
      `zeit.level2(merge="starfm")` (`force_l2ps_real.py --modes dump --merge starfm`, 152 s no núcleo), 23LKC 2023 sem BRDF:
      `boa` das dez bandas, `aod`, `wvp`, `hot`, `dst`, `vzn` e `qai` iguais nos 120.560.400 pixels (0 diferenças), alvos 218/0/1086
      como o FORCE. Não sobrou nada em aberto no STARFM.
  - **Lacunas menores, sem data:** ~~o STARFM~~ (feito, acima; antes: fora pela licença; provavelmente é obra do governo
    dos EUA, o que reabriria o caso) e o BAP paramétrico do FORCE (Frantz 2017, só como
    comparação ao de Griffiths 2013). O datacube em tiles, o Equi7 e o GLANCE não fazem falta,
    porque o Zeit monta a grade sob demanda (`like=`).
- **Self-test do Janus:** a Fenologia polar é pulada nos dados de teste, que são irregulares.
  Um dado regular no `tools/make_selftest_data.py` a cobriria.
- A temporada final cortada do `polar_metrics` (hoje medida; poderia ser NaN): decisão do
  usuário.

### O FORCE no Janus: duas janelas além das ferramentas (proposta de 2026-11-07)

O valor do FORCE está na cadeia, não em cada peça: ninguém quer o "Fold by period" sozinho, e
sim ir da série a um cubo de features ou a um mapa. No FORCE isso é um arquivo de parâmetros por
módulo, que é o que afasta o usuário. No Janus (35 ferramentas em 2026-11-07), as do FORCE estão
espalhadas por *Data preparation*, *Temporal dynamics* e *Change detection*, e quem não conhece o
FORCE não sabe a ordem.

Proposta: um caminho híbrido.

- **As ferramentas comuns ficam** como estão (paleta, MCP, scripts, *Copy Python*, self-test), e
  as novas (J4, NBAR, ImproPhe, merge, 23e-23g) também entram como ferramentas.
- **Por cima delas, duas janelas especiais**, no padrão da janela de classificação (abas e um
  bloco de diagnóstico "To look at"). Não uma janela por ferramenta: Tasseled Cap ou Standardize
  sozinhos cabem na janela comum.
- **As janelas são só orquestração:** cada etapa chama a ferramenta que já existe, com os
  mesmos parâmetros. O *Copy Python* dá a cadeia inteira, e a proveniência registra cada etapa.

**1. Time series analysis** (o TSA do FORCE, visual):

```
Time series analysis
[ Input ]  [ Steps ]  [ Output ]
 Série: S2 2018-2024 · índice: NDVI ▼ · máscara de qualidade ✓
 ☑ Clear-sky observations      ☑ Interpolate: RBF, 16 dias ▼
 ☑ Fold: por ano ▼  → STM: mediana, p10, p90, desvio ▼
 ☐ Linear trend  ☐ CAT  ☐ Polar phenology
 Gráfico no cursor: obs. brutas · limpas · interpolada · fold
 To look at: 2019 tem 6 obs. limpas · a última temporada é cortada
 Output: cubo de features → [Usar na Classification]
```

- O gráfico do pixel sob o cursor mostra cada etapa sobreposta.
- O diagnóstico aponta, por exemplo, anos com poucas observações limpas, a temporada cortada e
  a série irregular, que a Fenologia polar recusa.
- A saída vai direto à janela de classificação como features. É aí que está o ganho maior para
  o usuário final.

**2. Analysis-ready data (Level 2):** da pasta de L1 ou do STAC até um cubo harmonizado.

- Etapas em lista: correção atmosférica (23g), coregistro (23f), topografia (23e), NBAR, ajuste
  Landsat → Sentinel-2, merge de 20 m para 10 m, ImproPhe.
- Prévia na ROI e swipe de antes e depois.
- A janela lê dos metadados da cena ou do STAC o que as ferramentas soltas pedem como entrada.
  Isso resolve duas pendências da lista acima:
  - o sensor de cada data no J4;
  - os ângulos por pixel no NBAR.

**Ordem:**

1. A janela de TSA vem primeiro. As 8 ferramentas já existem e conferem com o Zeit (Janus
   1.16.0), então o trabalho é só de interface e serve para validar o padrão.
2. Depois a de Level 2. Ela começa pequena (ajuste espectral, Tasseled Cap, NBAR) e cresce com a
   23e, a 23f e a 23g. O J4 e o NBAR nascem já pensados para ela.

**Antes de implementar:**

- mapear como a janela de classificação está montada no `janus-app` (abas, tarefas,
  diagnóstico), o que ainda não se leu: até aqui só o `tools.json` e a captura do site;
- escrever o plano no `IDEIAS.md` do Janus;
- prever o `--selftest-ui`, as capturas e a página no site de cada janela.

## CBERS-4A WPM: fusão e correção atmosférica (pedido de 2026-11-08)

A pergunta veio de um amigo do usuário: dá para fazer a fusão do WPM e a correção atmosférica do
WPM com o que o Zeit tem e está implementando? O WPM tem a pancromática de 2 m (450-900 nm) e quatro
bandas de 8 m (azul, verde, vermelho, NIR), sem SWIR, sem cirrus e sem banda de vapor.

**O que o catálogo tem** (STAC do BDC/INPE, conferido em 2026-11-08): `CB4A-WPM-L2-DN-1` e
`CB4A-WPM-L4-DN-1`, em DN, e `CB4A-WPM-PCA-FUSED-1`, a fusão por PCA do INPE em 2 m, RGB com valores
de 1 a 255 e 0 como sem dado, desde 2023-03. Esse produto serve para olhar, não para índices nem para
nenhuma conta radiométrica. Não há WPM em reflectância de superfície.

### A fusão: `zeit.pansharpen`

O Zeit não tinha fusão pan + multiespectral: o ImproPhe e o `sentinel2_resmerge` resolvem outros
problemas. Feito em 2026-11-08 (Zeit 3.3.0):

- métodos conhecidos, escritos de memória, sem os artigos à mão (Brovey, Gram-Schmidt adaptativo, HPF, PCA para comparar
  com o produto do INPE), no core em Rust, porque o Janus liga o `zeit-core` direto;
- validação pelo protocolo de Wald (degradar, fusionar, comparar com o original);
- genérico (pedido do usuário): qualquer sensor, número de bandas e razão de resolução, inclusive não
  inteira, sem nada embutido sobre o WPM, que é só um caso de teste;
- atenção ao tamanho: 92 km de faixa a 2 m são cerca de 46 mil pixels de largura.
- resultado no protocolo de Wald, ERGAS: janela real do WPM (razão 4): cúbico 1,376, `hpf` 1,142, `gsa` 1,207,
  Brovey ajustado 1,232, `pca` 1,532; Landsat 8 (razão 2): cúbico 1,705, `hpf` 1,559, `gsa` 1,605, Brovey 1,796,
  `pca` 4,136. `gsa` e `hpf` superam o cúbico em todos os casos. O `pca` é fraco em cena vegetada: o PC1 é quase só o
  NIR (peso 0,998 no WPM), que a pan não enxerga. O kernel e o ganho padrão do `hpf` são escolhas do Zeit, calibradas
  nessas duas janelas;
- falta: as equações contra os artigos; modo fora da memória para a cena inteira (as estatísticas dadas de fora).

### A correção atmosférica

Não dá para fazer como o FORCE, por falta de SWIR. A cadeia portada na 23g só conhece Landsat e
Sentinel-2 (`Mission`, e as tabelas de RSR de `radtran_tables.rs`).

| Peça | Situação para o WPM |
| --- | --- |
| Transferência radiativa, ozônio, topografia | reaproveitáveis: o motor não depende do sensor |
| RSR das 5 bandas | faltam; precisam vir do INPE/CRESDA (não se achou tabela publicada numa busca rápida) |
| Calibração DN → radiância → TOA | falta, com coeficientes válidos para a data |
| Leitor dos metadados do WPM | falta |
| Máscara de nuvem | o Fmask não serve, porque depende de SWIR: outro método, próprio ou do INPE |
| Aerossol (AOD) | ponto crítico: os alvos escuros do FORCE foram pensados para sensores com SWIR (a confirmar o que sobra sem ele); o caminho realista é AOD externo (CAMS ou MERRA-2) |
| Vapor d'água | sem banda própria: fonte externa, como o FORCE já faz no Landsat |

O caminho viável é o motor radiativo que já existe, com AOD e vapor externos e uma máscara de nuvem à
parte. O resultado é uma reflectância razoável, de qualidade inferior à de um sensor que estima o
próprio aerossol; a validação seria contra Sentinel-2 ou Landsat do mesmo dia. Para quem precisa das
duas coisas, a ordem é corrigir as bandas de 8 m e só depois fusionar.

**O que destrava:** as RSR e os coeficientes de calibração do WPM. Sem eles, não vale começar.

**Atualização de 2026-12-19: as duas coisas existem e são públicas.**

- RSR: o INPE publica em https://data.inpe.br/dados/cbers-4a/ (CC BY 4.0) a planilha
  `CB4A_WPM-Spectral_Response.xlsx` (https://data.inpe.br/dados/wp-content/uploads/sites/8/2025/08/CB4A_WPM-Spectral_Response.xlsx):
  colunas `Wavelength, PAN, B1, B2, B3, B4`, de 350 a 1000 nm a cada 1 nm, normalizadas a pico 1. Meia altura:
  PAN 532-901, B1 455-521, B2 520-591, B3 637-695, B4 773-889 nm. Há as do MUX e da WFI (duas câmeras) também.
- Calibração: cada banda do `CB4A-WPM-L2-DN-1` tem um XML (asset `BANDn_xml` no STAC) com
  `<absoluteCalibrationCoefficient>` por banda (cena de 2026-12-18: 0,184 / 0,291 / 0,298 / 0,233 / 0,179 para
  0 a 4), o ganho e os estágios do detector, `sunPosition` (elevação e azimute), o horário e o caminho do arquivo
  de calibração carregado (`.../CBERS-4A/WPM/20191220010000000.cal`: coeficientes de dezembro de 2019, sem
  atualização pelo envelhecimento do sensor, ao que parece). A convenção (L = coef x DN ou L = DN / coef) e a
  unidade não estão no XML: conferir contra Landsat ou Sentinel-2 do mesmo dia antes de usar.
- Ainda faltam: o leitor do XML, a máscara de nuvem sem SWIR e o AOD externo. O plano está na Fase 32
  (só se pedida).

## Fase 24: limites de talhão pelo stochastic watershed (pedido de 2026-11-13)

O ponto de partida é o notebook `MappingDemo` de um amigo do usuário (Baumann, agosto de 2020;
inspirado no tutorial de Emmanuelle Gouillart), que pediu a implementação: **o código pode ser
lido e portado direto** (o autor autorizou; não é caso de sala limpa). Ele segmenta os medoides
da banda B5 (SWIR1) do Landsat de 2000 e de 2019 assim:

1. estica o histograma entre os percentis 2 e 98;
2. gradiente: `black_tophat(img, 3) - 0,5 * img`, depois uma dilatação;
3. 500 watersheds, cada um com 1000 marcadores uniformes, desbastados para ficarem a 20 px ou mais
   uns dos outros (k-d tree, guloso), coloridos por `vertex_coloring` (pyamg) e dilatados por um
   disco de raio 3; máscara `B5 > 2000`;
4. a frequência com que cada pixel cai numa fronteira (`find_boundaries(connectivity=4)`, que em 2D o
   scikit-image lê como o quadrado 3x3 cheio, 8-conexo, modo `thick`: fronteiras de 2 px; a máscara
   `B5 > 2000` entra em cada watershed, e a borda dela conta como fronteira);
5. histerese em 0,3 e 0,6 × 500 (contagens estritamente maiores que 150 e 300), rótulos do
   complemento mais 1 (a rede de fronteiras vira o rótulo 1, um marcador só no passo 6), objetos com
   menos de 50 px fora;
6. um watershed final sobre a imagem original, com essas regiões como marcadores, e a floresta
   (B5 ≤ 2000) zerada.

O método é o stochastic watershed (Angulo & Jeulin 2007, ISMM). O objetivo do usuário é rodar no
**Gran Chaco inteiro** (cerca de 1,1 milhão de km², 1,2 bilhão de pixels a 30 m), **validar antes
em áreas conhecidas** (Brasil, CAR) e **melhorar a precisão** com análise de sensibilidade e
outras técnicas. Os arquivos do amigo (`tileID_305_B5-medoid_*.tif`) e a saída dele não estão
disponíveis por enquanto; a paridade é contra o código do notebook rodado por nós (precisa de
scikit-image, pyamg e scikit-learn, só no ambiente de teste).

### O que o Zeit já tem

- Sobel (`texture.rs`), `sieve` (objetos pequenos, `postproc.rs`), morfologia binária e
  `Strel` (`fmask/mlab.rs`), rótulos de componentes (Fmask), k-d tree (AOA), o percentil.
- Mosaicos: `medoid.rs`, `bap.rs`, `build_annual_composites`, `gee_tiles`/`stac_tiles`.
- Escala: `run_tiles` (tiles, journal, Slurm), threads presas pelo `_threads`.
- Polígonos: `snic_to_polygons` (transform, CRS, colunas). Avaliação: `zeit.accuracy`,
  `spatial_folds`, `sampling_design`.
- Embeddings anuais (AlphaEarth, TESSERA), que só servem dos anos recentes.

Falta: morfologia em tons de cinza (black top-hat, dilatação), o watershed por marcadores,
histerese, `find_boundaries` e as medidas de acurácia de segmentação.

### A API proposta

- **`zeit.fields(cube, ...)`** devolve um `Dataset` com `labels (y, x)` (int32, 0 fora da máscara),
  `boundary (y, x)` (a probabilidade de fronteira, de 0 a 1) e `gradient (y, x)`, os parâmetros nos
  `attrs`; `zeit.fields_to_polygons(res)` (como `snic_to_polygons`) dá um `GeoDataFrame` com área (ha), perímetro e compacidade. Parâmetros:
  - `gradient=`: `"tophat"` (o do notebook), `"sobel"`, `"multitemporal"` (o Sobel de cada data e
    banda padronizadas, combinado por máximo ou soma), ou um `DataArray` pronto (um mapa de bordas
    aprendido, por exemplo);
  - `method="montecarlo"` (padrão, o do notebook: os limiares dele valem para ele; a troca do padrão espera a 24e) ou `"exact"` (ver abaixo), com `realizations=`,
    `markers=` (quantos, ou a densidade por km²), `min_distance=` (px), `marker_radius=`,
    `noise=` (Bernander et al. 2013) e `random_state=`;
  - `low=`, `high=` (a histerese, em fração), `min_size=` (px), `final="image"` (como no notebook)
    ou `"gradient"`;
  - `mask=` (um `DataArray` booleano, por exemplo a floresta de uma classificação) ou
    `mask_threshold=` (o `B5 > 2000` do notebook, na escala de quem chama);
  - `preset="notebook"`: todos os valores do notebook, para reproduzi-lo de ponta a ponta;
  - `n_jobs=`.
- Peças soltas, para quem quiser montar outro caminho: `zeit.watershed(elevation, markers,
  mask=)`, `zeit.stochastic_watershed(gradient, ...)` (só a probabilidade) e
  `zeit.edge_gradient(cube, ...)`.
- **`zeit.segmentation_accuracy(pred, reference, tolerance=1)`**:
  - fronteiras: precisão, revocação e F, com tolerância em px (transformada de distância);
  - objetos: sobre- e sub-segmentação (Clinton et al. 2010), fração dos talhões de referência com
    IoU ≥ 0,5;
  - distribuição de tamanhos: quantis, Wasserstein e KS entre as áreas, por classe de tamanho;
  - com `kind="property"` (o CAR): só a revocação das divisas e a fração de talhões que
    **atravessam** uma divisa de imóvel (erro de sub-segmentação). O CAR delimita imóveis, não
    talhões, então a precisão contra ele não vale.
- CLI: `zeit fields` (e `--polygons`), como `zeit snic`.

### A probabilidade exata (o que torna o Chaco barato)

No Monte Carlo, cada realização custa um watershed: 500 por tile. A versão exata (Meyer &
Stawiaski 2010; Malmberg & Luengo Hendriks 2014, Pattern Recognition Letters 47:80) sai de uma
passada de Kruskal sobre as arestas entre pixels vizinhos, ordenadas pelo gradiente. Quando a aresta
e junta as componentes A e B (tamanhos a e b em n pixels), ela é fronteira se A e B têm marcador
cada uma; com N marcadores uniformes:

    P(e) = 1 - (1 - a/n)^N - (1 - b/n)^N + (1 - (a + b)/n)^N

A fórmula vale para as arestas da floresta geradora mínima. Uma aresta que fecha um ciclo (numa
crista, todas menos a do ponto de sela) é fronteira quando alguma aresta da floresta no caminho
entre as suas pontas é cortada; ela recebe o **máximo de P nesse caminho**, um limite inferior (a
probabilidade da união). Dar-lhe 0, ou o P da fusão que primeiro juntou as suas pontas, apaga as
cristas: o mapa fica com correlação 0,07 com o Monte Carlo (medido na 24b). A probabilidade de
cada pixel é a máxima das arestas que tocam nele. O custo é O(E log E) por tile (duas passadas de
union-find; 0,16 a 0,28 s em 1000 × 1000, cerca de 100 bytes por pixel), ou O(E) com o gradiente
quantizado e ordenação por contagem. **O modelo de marcadores é outro:** uniformes e de um pixel,
sem distância mínima nem disco. Os limiares da histerese não se transferem do notebook; eles são
calibrados na validação (24e). A conferência da versão exata é estatística, contra o Monte Carlo do
corte da floresta com o mesmo modelo de marcadores: nas arestas da floresta ele converge para P
(dentro de 5 sigmas, com 20.000 realizações); nas outras fica acima do limite, em média 0,02 a 0,1
acima (até 0,5 numa aresta), e o mapa de pixels exato tem correlação 0,97 a 0,99 com o dele.

### Validação: onde e contra o quê

As fontes foram conferidas em 2026-11-14 (os scripts e as versões estão em
`benchmarks/fields/validation/`):

- **Brasil:**
  - CAR (`AREA_IMOVEL`): o download oficial agora é só por estado e tem captcha de imagem, então
    fica manual. O espelho em GeoParquet do source.coop (instantâneo do SICAR de 2026-07-16, 3,3 GB)
    é lido só nas linhas que caem no município (bbox), filtrando pelo prefixo `UF-IBGE7-` do
    `cod_imovel`. Não há licença publicada: serve para validar, não para redistribuir.
  - Pivôs centrais: a última camada que se baixa por script é a de 2019 (ANA/Embrapa, FeatureServer
    do SNIRH). A de 2022 (ANA/INPE) e a de 2024 (Embrapa) não têm download.
  - As áreas de teste:
    - Porto Murtinho (MS, 5006903), no Chaco brasileiro, quase só pastagem, sem pivôs;
    - Sorriso (MT, 5107925), lavoura mecanizada, 173 pivôs em 2019;
    - Luís Eduardo Magalhães (BA, MATOPIBA), onde o Fields of The World tem 1.854 talhões
      desenhados à mão (2019/20, CC-BY-4.0). É o único trecho do Brasil no FTW.
- **Chaco:** as anotações Trazo (WRI/ASU, CC-BY-4.0, desenhadas à mão sobre mosaicos Planet)
  cobrem o Chaco seco (2020), o Chaco úmido (2022) e o Paraguai (2024). Elas substituem a
  amostra que seria digitalizada à mão, se os talhões de cada recorte estiverem completos (a
  conferir). O Planet NICFI acabou em 2025, e o FTW não cobre o Paraguai, a Argentina nem a
  Bolívia.
- Para comparar com modelos (24f), há as previsões do FTW global (Sentinel-2, 2024-25, CC-BY-4.0)
  e as do Trazo (2023-24), que cobrem o Chaco. São saídas de modelo, não referência. O cadastro do
  Paraguai (SNC, 2,2 milhões de parcelas) tem o papel do CAR lá.
- Mosaicos de entrada: Landsat C2 L2, um medoide anual (como o notebook) e mosaicos sazonais
  (para o gradiente multitemporal), de 2000 e de 2019; Sentinel-2 de 2019 para comparar
  resoluções.

### Etapas

- **24a: as peças no `zeit-core`.**
  - watershed por marcadores igual ao `skimage.segmentation.watershed`: fila de prioridade por
    (valor, idade), conectividade 1 ou 2, máscara;
  - morfologia em tons de cinza (dilatação, erosão, black/white top-hat; quadrado e disco), o
    `rescale_intensity` por percentis;
  - histerese (`apply_hysteresis_threshold`), `find_boundaries`, rótulos, `relabel_sequential`;
  - o desbaste de marcadores do notebook (`trim_close_points`).

  Teste: igual ao scikit-image **pixel a pixel** com os mesmos marcadores, em imagens sintéticas e
  num recorte Landsat; empates de propósito para conferir a ordem por idade.
- **24b: o stochastic watershed.** Monte Carlo com as realizações em paralelo (`n_jobs`, com as
  probabilidades somadas sem guardar as 500 segmentações, que o notebook guarda) e a versão exata
  (union-find). Testes:
  - o Monte Carlo do Zeit e o laço do notebook com os mesmos marcadores (exportados de uma
    execução do notebook) dão a mesma contagem;
  - a versão exata contra um Monte Carlo longo, com o mesmo modelo de marcadores (convergência).
- **24c: `zeit.fields`, `zeit.fields_to_polygons` e o CLI.** Com `preset="notebook"`, o caminho inteiro
  (passos 1 a 6) igual ao notebook rodado por nós, dados os marcadores. `zeit.edge_gradient` com
  `"tophat"`, `"sobel"` e `"multitemporal"`.
- **24d: dados de validação e `zeit.segmentation_accuracy`.** Os scripts de download (CAR, pivôs),
  os mosaicos das áreas de teste, a amostra a digitalizar no Chaco. As métricas, testadas em casos
  feitos à mão (talhão partido em dois, dois juntos, borda deslocada 1 px).
- **24e: análise de sensibilidade** (**feita**, ver abaixo), em `benchmarks/fields/`, nas áreas de
  teste:
  - convergência: quantas realizações bastam (a diferença para a versão exata ou para 2000
    realizações);
  - um fator por vez em torno do padrão, e depois Morris (efeitos elementares) com uns 8
    parâmetros (marcadores ou densidade, distância mínima, raio, realizações, `low`, `high`,
    `min_size`, gradiente, `final`), cerca de 200 rodadas;
  - grade fina só nos 2 ou 3 que importarem;
  - as respostas: F de fronteira, sobre- e sub-segmentação, a distância entre as distribuições de
    tamanho, a estabilidade entre sementes;
  - os limiares escolhidos por validação cruzada espacial (`spatial_folds`), nunca na área em que
    se mede.
- **24f: as melhorias** (**feita**, ver abaixo), cada uma medida contra a base da 24e (fica só o
  que ganha):
  - gradiente multitemporal e multibanda, em vez do medoide de uma banda;
  - exata contra Monte Carlo; Monte Carlo com ruído (Bernander et al. 2013);
  - densidade de marcadores ligada ao tamanho esperado dos talhões;
  - o watershed final sobre o gradiente em vez da imagem;
  - um corte da hierarquia (a versão exata dá uma árvore de graça) no lugar da histerese;
  - gradiente de embeddings (AlphaEarth, TESSERA), só nos anos recentes;
  - comparação com um modelo pré-treinado (Fields of The World, em Sentinel-2) em 2019, nas
    mesmas áreas: quanto se perde ou se ganha a 30 m.
- **24g: escala.** Tiles com borda sobreposta (o dobro do maior talhão esperado), a probabilidade
  só no miolo, a costura dos rótulos entre tiles (union-find nas bordas) e dos polígonos. O tempo é
  medido em 10 tiles e extrapolado antes de rodar tudo. **O download decide o custo:** o Landsat
  cru de dois anos do Chaco chega a terabytes. O caminho provável são os mosaicos feitos no GEE
  (`gee_tiles`) e baixados prontos. Isso vai ser decidido com o usuário antes de baixar.

  **Feita a parte de código (2026-11-14).** `zeit.fields_tiled(src, out, tile=512, overlap=)` e
  `zeit fields --tile`:
  - **Como funciona:**
    - o raster é lido por janela;
    - o gradiente usa estatísticas da imagem inteira (exatas até 16 Mpx por camada, depois uma
      amostra em grade);
    - a probabilidade sai só no miolo de cada tile;
    - a histerese e o watershed rodam na janela estendida;
    - a costura une os rótulos frente a frente nos seams quando a rotulação estendida de um dos dois
      tiles os dá iguais;
    - grava `labels.tif`, `boundary.tif` e `fields.gpkg` (um polígono por campo, unido entre blocos).
  - **Parâmetros:** a semente de cada tile vem de (semente, linha, coluna), então o resultado é o
    mesmo com qualquer `n_jobs`. A densidade de marcadores é obrigatória, e uma contagem por imagem
    é recusada. O overlap padrão é max(64, 4 × `min_distance`).
  - **No LEM** (1,8 Mpx, 3 × 3 tiles), o tiled concorda com o `fields` inteiro tanto quanto o
    `fields` com outra semente: F 0,971 contra 0,969.
  - **Tempo:** 9,1 s por Mpx de núcleo com 8 threads. Os tiles de 512 custam menos que os de 2048,
    apesar do overlap maior. Extrapolado, dá cerca de **3,4 h por ano** para 1,2e9 pixels (o Chaco
    a 30 m), com a máquina ocupada. **O custo é o download, não o cálculo.**
  - **Riscos:**
    - histerese ligada além do overlap;
    - `min_size` de objetos cortados na janela estendida;
    - a união em cadeia nos seams;
    - não há retomada.
- **24h: tutorial e API.** A comparação 2000 × 2019 da distribuição de tamanhos de talhão como
  exemplo; as referências conferidas nos artigos antes de citar.

  **Feita (2026-11-14)** em `docs/tutorials/fields.md`. O exemplo é uma janela de 30 km no Chaco
  paraguaio, cerca de 55 km a sudoeste de Filadelfia, com a máscara de floresta:
  - de 860 talhões em 2000 para 1058 em 2019;
  - a área em talhões vai de 35% para 43% da janela;
  - a mediana quase não muda: 30 para 32 ha, dentro do que a densidade de marcadores move.

  A API confere com a documentação, e as citações foram conferidas no Crossref e no arXiv.
  Angulo & Jeulin 2007 não tem DOI: foi conferido pelas listas de referência de quem o cita.

### Riscos

- Talhões vizinhos sem contraste (a mesma cultura dos dois lados de uma cerca) se fundem: a 30 m,
  uma estrada ou cerca estreita não aparece. O gradiente multitemporal ajuda, mas não resolve
  tudo.
- O CAR é autodeclarado: imóveis sobrepostos e divisas erradas. Filtrar pela situação do
  cadastro e tratar os resultados como indicativos.
- A paridade com o scikit-image pode falhar em empates (a ordem por idade) e em valores de ponto
  flutuante iguais; a 24a testa isso de propósito.
- O limiar de floresta do notebook (2000) está na escala de reflectância dele (× 10000); no Zeit
  vira um parâmetro na escala do cubo.

### 24e: o que a sensibilidade mostrou (2026-11-14)

Em `benchmarks/fields/sensitivity/` (o README diz a ordem e o custo; as saídas, inclusive
`report_24e.md`, ficam em `ZEIT_FIELDS_DATA/sensitivity/`, fora do git). São 64 casos:
- 45 janelas do Chaco e 12 do Chaco úmido (Trazo, com a região nos footprints dos chips);
- LEM (FTW);
- Sorriso (CAR e pivôs);
- Porto Murtinho (CAR).

Os estágios 1 + 2 do harness são iguais ao `zeit.fields` (teste). Gastou cerca de 3 h de cômputo
com 8 threads.

- **Realizações:** de R = 25 a 2000, F a 1 px muda ≤ 0,004 e o desvio entre sementes é ≤ 0,004 em
  R = 200. A decisão da histerese muda em 1,3–2,6% da fronteira em R = 200. 100–200 bastam.
- **OAT** (amplitude de F a 1 px):
  - no Chaco pesam `min_distance` (0,63, mas 0 e 5 colapsam as janelas pequenas por densidade)
    e a máscara (0,15);
  - no LEM pesam o gradiente (tophat 0,40, sobel 0,70, multitemporal 0,75) e `markers` (0,11);
  - `high`, `final` e `coloring` ficam abaixo do ruído entre sementes (≤ 0,004).
- **Morris** (20 trajetórias, 8 fatores, marcadores como densidade por Mpx):
  - a densidade, o tipo de máscara e o gradiente lideram em todos os grupos;
  - `min_size` é o último;
  - sigma ≈ mu*, ou seja, interações fortes;
  - F sobe até 400–1000 marcadores/Mpx e fica plano.
- **A máscara absoluta `swir16 > 2000` não se transfere:**
  - tira 55% do CAR de Porto Murtinho e 15% das referências do Chaco úmido;
  - só ganha no Chaco (0,74 contra 0,67 sem máscara).
- **A exata, com os limiares do notebook, funde quase tudo** (US ≈ 0,95 no Chaco). Só funciona com
  `low` em 0,01–0,05 e, mesmo com densidade igual, perde para o Monte Carlo em D e `matched`.
- **Validação cruzada espacial** (F held-out; padrão do notebook → escolhido nos outros folds →
  ótimo in-sample):
  - entre os 5 grupos (LOGO): 0,501 → 0,590 → 0,676;
  - LOGO com o gradiente fixo em tophat: 0,501 → 0,513 → 0,591, ou seja, o ganho vem quase todo do
    gradiente;
  - no Chaco, por clusters k = 5: 0,685 → 0,699 → 0,714, ou seja, o padrão já está a 0,01–0,03 do
    ótimo;
  - a escolha recorrente foi sobel, sem máscara, `low` 0,1–0,3 e `min_size` 0;
  - D por LOGO: 0,548 → 0,410;
  - `low` = 0,5 e `min_size` = 0 caem na borda da grade em vários folds: estender antes de fixar.
- **O `matched` baixo (0,04–0,20 no Chaco com F 0,72) não é bug. São três causas:**
  - **fusões:** 69–89% dos campos sem par, com o objeto previsto 3 a 8 vezes maior que o campo;
  - **recorte:** 53–78% dos campos do Trazo saem da região dos chips, e o `|p|` é contado na grade
    inteira;
  - **rede de fronteira:** ocupa 16–25% da região.

  Recortando a previsão na região, `matched` vai de 0,19 a 0,31. Preenchendo também a rede e
  recortando nos campos, vai a 0,42.

**Para a 24f:**
- **Candidatos a padrão** (decidir medindo):
  - `gradient="sobel"`, ou multitemporal quando houver pilha;
  - marcadores por área (cerca de 600/Mpx) em vez de 1000 por janela;
  - `low` 0,2, `min_size` 0–10, sem máscara (ou relativa à janela, como o percentil 20);
  - `preset="notebook"` guarda os valores dele.
- **O que atacar:**
  - a sub-segmentação, que é a fraqueza principal;
  - o multitemporal na validação cruzada;
  - a grade da validação cruzada estendida;
  - em `segmentation_accuracy`, uma opção de recortar a previsão pela região e de ignorar os campos
    cortados por ela.

### 24f: o que entrou e o que não entrou (2026-11-14)

Medido no harness da 24e (`report_24f.md` e `report_ftw.md` em `ZEIT_FIELDS_DATA/sensitivity/`):

- **Entrou no pacote:**
  - `marker_density` (marcadores por milhão de pixels);
  - `mask_quantile` (máscara relativa ao percentil da imagem);
  - `combine="mean"` no multitemporal;
  - `segmentation_accuracy(clip=, complete_only=)`, que dá exatamente o `matched_in` do harness
    em 800 de 800 pares;
  - pixels de gradiente não finito ficam fora da inundação nos dois métodos (a exata dava erro).
- **Novos padrões** (a escolha minimax-regret da validação cruzada estendida: 4 gradientes, 4
  densidades, 4 máscaras, `low` de 0,02 a 0,7, `min_size` de 0 a 50):
  - Sobel numa imagem, multitemporal pela média numa pilha;
  - 200 realizações, 1000 marcadores/Mpx;
  - `low` 0,1, `min_size` 10, sem máscara.

  F de borda a 1 px, do notebook para o novo:

  | grupo | notebook | novo |
  |---|---|---|
  | Chaco | 0,718 | 0,660 |
  | Chaco úmido | 0,496 | 0,593 |
  | LEM | 0,403 | 0,676 |
  | Sorriso | 0,373 | 0,488 |
  | Porto Murtinho | 0,516 | 0,737 |
  | **média** | **0,501** | **0,631** |

  D vai de 0,548 a 0,415. Entre os 5 grupos, a mesma regra dá 0,618 held-out.
- **Só perde no Chaco seco**, onde a máscara de floresta do notebook paga: com `swir16 > 2000`, o
  novo vai a 0,742. Nenhuma configuração única vence em todos os grupos.
- `preset="notebook"` agora repõe todos os valores do notebook não dados.
- **Não entraram:**
  - **Ruído gaussiano no gradiente por realização** (aproximação de Bernander et al. 2013, sem o
    artigo conferido): F +0,02 só em Sorriso e Porto Murtinho, D piora (0,415 → 0,45).
  - **Corte da hierarquia** das probabilidades de aresta, da exata ou do Monte Carlo, no lugar da
    histerese: F held-out 0,536–0,559 contra 0,576. Ele sobe o `matched` onde os talhões são
    pequenos (exata: 0,38 contra 0,17 no Chaco), mas colapsa no LEM e em Sorriso.
  - **A exata como padrão:** continua atrás do Monte Carlo.
  - **O watershed final sobre o gradiente:** sem efeito, já na 24e.
- **O `matched` não segue F.** Nos talhões pequenos (Chaco) ele sobe com a densidade (0,12 → 0,24
  de 600 a 2000/Mpx); no LEM e em Sorriso, cai. A densidade ligada ao tamanho esperado dos talhões
  segue em aberto.
- **FTW global previsto** (Sentinel-2 a 10 m, 2024 e 2025) contra as mesmas referências.

  F por grupo, FTW 2024 contra o `zeit.fields` novo:

  | grupo | FTW 2024 | `zeit.fields` novo |
  |---|---|---|
  | Chaco | 0,615 | 0,658 (0,742 com máscara) |
  | Chaco úmido | 0,264 | 0,592 |
  | LEM | 0,860 | 0,675 |
  | Sorriso | 0,512 | 0,487 |
  | Porto Murtinho | 0,395 | 0,716 |
  | **média** | **0,529** | **0,626** |

  - FTW 2025: 0,455 de média.
  - D_w: FTW 0,556 contra 0,416 do novo.
  - **O FTW só ganha no LEM**, cuja referência é do próprio FTW e talvez do treino dele. No Chaco
    ganha na mediana por janela (0,74 contra 0,70), mas perde na média e em D.
  - Os anos não batem (referências de 2019–2022), e o FTW cobre só cerca de 10% do Chaco úmido.
  - O filtro de confiança ≥ 69, que só existe no Chaco, derruba a revocação (F 0,43).
- **Fica para depois:** o gradiente de embeddings. O AlphaEarth pede a autenticação do usuário no
  GEE e o TESSERA é um download à parte; os dois só cobrem os anos recentes.

### Achados nas ferramentas de mosaico (24e) — **corrigidos (2026-11-14, a pedido do usuário)**

Correções em `zeit/cube.py`:
- **Máscara Landsat:** os bits 0–4 (fill, dilated cloud, cirrus, cloud, shadow) em 0 e o bit 6 em
  1; neve e água continuam claras.
- **Plataforma:** `platforms=` e `slc_off=`. O Landsat 7 depois de 2003-05-31 sai por padrão, menos
  no BAP, que já lhe dá peso 0,5.
- **Grade:** `align="native"` põe a grade na do próprio Landsat (15 mod 30) quando o CRS e a
  resolução são os das cenas. Isso vale também para o gêmeo de hemisfério, porque o Planetary
  Computer guarda o Landsat do sul na zona norte, com northings negativos.
- **Saídas novas:** `clear_count=True` dá a coordenada `n_clear`, e `attrs["scenes"]` sai sempre.
- **Erros de leitura:** uma `ReadErrorWarning` por arquivo que vira nodata.

Na janela de Sorriso de 2019, o resultado é idêntico em 100% dos pixels ao mosaico de `mosaics.py`.

O texto original segue:

Os mosaicos das áreas de teste (`benchmarks/fields/validation/mosaics.py`) contornaram, sem mexer no
pacote, quatro falhas de `build_annual_composites` / `cube.py`. Corrigi-las muda saídas existentes:

- não há filtro de plataforma, então o Landsat 7 SLC-off (com listras) entra nos compostos;
- a máscara Landsat de `_clear_mask` usa só o bit 6 (clear) do `QA_PIXEL`, que **não exclui sombra
  de nuvem**; o certo é fill, dilated cloud, cirrus, cloud e shadow em 0, e clear em 1;
- a grade de saída não é escolhível: o `stackstac` arredonda os limites a múltiplos de 30 m, e a
  grade fica 15 m fora da do Landsat (reamostragem à toa);
- não sai a contagem de observações claras por pixel nem a lista das cenas usadas (o script usou
  as privadas `build_time_series` + `_composite_block`).

E `ERRORS_AS_NODATA` engole um TIFF corrompido em silêncio (aconteceu numa banda azul de
2022-06-30, cena 227079): deveria ao menos avisar.

## Fase 25: o Level 2 em lote até um cubo (o `force-level2` no Zeit) (proposta de 2026-11-14) — **Feito** (25a–25d, aceite em cena real em 2026-11-14)

A pergunta do usuário foi se valem funções que juntem várias outras num processamento inteiro.
A resposta: só onde a cola entre as etapas é difícil (memória, disco, retomada, máscaras, grade),
não onde se encadeiam três chamadas que um tutorial mostra. A primeira, e por enquanto a única, é
esta: depois da Fase 23 o `zeit.level2` corrige **uma cena**, e uma série pede, à mão,
`find_l1c` → `download_l1c` → `download_dem` → `level2` cena a cena → salvar → empilhar no tempo →
os bits da QAI como máscara. O que torna isso difícil:

- cada cena chega a 21,6 GiB de RAM (28,7 GiB com o merge), então as cenas correm uma por vez e
  vão para o disco;
- um ano de um tile são dezenas de cenas e horas de processamento: tem de retomar de onde parou e
  seguir quando uma cena falha;
- o DEM é o mesmo para as cenas do tile e se baixa uma vez;
- o `qa_mask` e o `qa_to_fmask` não leem a QAI do FORCE (não há a regra `"force"`);
- o mesmo produto aparece em mais de uma versão de processamento (`N0500`, `N0509`...).

**Princípio:** a função é feita só das funções públicas, sem lógica própria além da orquestração,
e o cubo dela é igual, bit a bit, ao das chamadas feitas uma a uma (isso é um teste). As opções de
cada etapa vão por um dicionário (`level2_kw=`), não achatadas na assinatura. O FORCE organiza a
saída num datacube em tiles próprios (Equi7, GLANCE), que a Fase 23 deixou de fora; aqui os
produtos ficam na grade do tile MGRS, e outra grade vem do `like=`.

### A API proposta

- **`zeit.level2_series(tile, start, end, out_dir, *, max_cloud=..., products=None, dem="glo30",
  level2_kw=None, mask="force", like=None, keep_safe=False, n_jobs=8)`**:
  - `products=`: um `DataFrame` do `find_l1c` (ou uma lista de nomes), no lugar da busca;
  - em `out_dir`, uma pasta por cena (`.zeit.save`: `boa.tif`, `qai.tif`, ...), o DEM do tile e um
    diário (como o do `run_tiles`): o que já está feito é pulado, a cena que falha fica registrada
    com o erro e o lote segue; no fim, a lista das que falharam;
  - o `.SAFE` é apagado depois do sucesso, salvo `keep_safe=True`;
  - de versões do mesmo produto, fica a de processamento mais recente;
  - devolve o cubo lazy `(time, band, y, x)`, lido dos arquivos escritos, com o `time` da tomada e,
    por data, o produto, o sensor e o resumo do Fmask numa tabela nos `attrs`. A forma exata (a
    reflectância em 0 a 1 com NaN onde a máscara tira, ou o `int16` com a QAI ao lado) fica para a
    25c, conferida contra o que o `temporal_metrics`, o `ccdc` e o `regularize_time_series` leem;
  - `like=`: os produtos na grade de outro raster, pelo warp do `load_raster(like=)` (a QAI por
    vizinho mais próximo).
- **`zeit.qa_mask(qai, "force")`** e **`zeit.qa_to_fmask(qai, "force")`**: os bits da QAI do
  FORCE (a tabela de "Reading the QAI flags" no tutorial de Level 2), que servem também a quem
  já tem ARD do FORCE.
- **CLI:** `zeit level2` para uma cena (`.SAFE` ou nome) e para um lote (`--tile`, `--start`,
  `--end`, `--out`). Hoje o `cli.py` não tem `level2`, `find` nem `download`.
- **Threads:** o `level2` com `n_jobs`, e o download da próxima cena durante o processamento da
  atual só se o total ficar em 8.

### Etapas

- **25a: a regra `"force"`** no `qa_mask` e no `qa_to_fmask`. Teste: cada bit da tabela do
  tutorial, em códigos feitos à mão, e a QAI de um `level2` real.
- **25b: a orquestração.** A busca, o download, o DEM uma vez, o `level2`, o salvamento, o diário,
  a retomada, as falhas, as versões duplicadas, o `.SAFE` apagado. Testes:
  - com o download e o `level2` trocados por versões sintéticas (`monkeypatch`): a ordem das
    etapas, a retomada depois de uma falha no meio, uma cena que falha e o lote que segue;
  - de aceite: um mês do tile 23LKC (umas seis cenas), com o cubo igual ao do `level2` chamado
    cena a cena.
- **25c: o cubo.** A leitura lazy dos arquivos, o `time`, os `attrs`, a máscara e o `like=`. Teste:
  o cubo vai direto para o `temporal_metrics` e o `ccdc` sem conversão.
- **25d: o CLI, o tutorial e a API.** Uma seção "Uma série inteira" no `sentinel2-level2.md`, com
  "o mesmo em N chamadas" ao lado, para quem quiser trocar uma etapa.
- **Depois, se houver demanda:** vários tiles numa grade só (o `like=` e o `run_tiles`); o
  Landsat L1, que depende do item da Fase 23. No Janus, ver se a ferramenta de Level 2 já cobre uma
  pasta de cenas antes de repetir a orquestração.

### Riscos

- **Disco:** o `.SAFE` e os produtos de um tile por um ano chegam a centenas de GB. Medir numa
  cena e avisar antes de começar, pelo tamanho estimado.
- **Tempo:** cerca de 2,5 min por cena só no `level2` (146 s medidos), mais o download: um ano de
  um tile leva horas. A retomada não é opcional.
- **A rede:** o Earth Search e o bucket público do Google podem falhar ou limitar no meio do lote.
  Cada arquivo vai por `.part` (como no `download_l1c`), e a cena é tentada de novo na retomada.
- **Cenas na borda da órbita** cobrem só parte do tile: entram no cubo, com sem dado no resto.

### O que foi feito, e onde fugiu do plano

- **25a:** `qa_mask(qai, "force")` e `qa_to_fmask(qai, "force")`. A triagem é a padrão do FORCE, tirada do fonte e não
  suposta: `SCREEN_QAI = NODATA CLOUD_OPAQUE CLOUD_BUFFER CLOUD_CIRRUS CLOUD_SHADOW SNOW SUBZERO SATURATION`
  (`param-aux.c:1011`), aplicada como no `use_this_pixel` (`quality-hl.c:42-66`): os bits 0, 1-2, 3, 4, 8 e 9 zerados
  (máscara 0x31F). A água fica. No `qa_to_fmask`, a precedência do `landsat_c2` (sem dado, nuvem, sombra, neve, água);
  sub-zero e saturação não têm código Fmask, então um 0 ali não implica usável no `qa_mask`. A lista não é configurável.
- **25b:** `run_series` em `zeit/_level2_series.py`. Uma cena por vez, a pasta escrita como `.part-<nome>` e o marcador
  `.zeit-level2.json` gravado dentro dela antes do `os.replace` (não há pasta final sem marcador); a retomada vem dos
  marcadores (como no `run_tiles`), o diário `level2_series.json` é só informativo; marcador de outras opções dá
  `FileExistsError` antes de qualquer cena. O MDE do GLO-30 é baixado uma vez, da primeira `.SAFE`. O `.SAFE` de uma cena
  que falhou fica, para o download retomar; um `.SAFE` local dado pelo usuário nunca é apagado. De versões do mesmo
  produto fica a de baseline maior e, no empate, a de geração mais recente. O aviso de disco vem depois da primeira cena.
- **25c:** `zeit.level2_series` (o `run_series` mais o cubo) e `zeit.load_level2_series(out_dir)`, que reabre sem
  reprocessar. O cubo é `(time, band, y, x)` `float32` lazy, reflectância x 10000 (a escala padrão do `ccdc`), NaN no fill
  e, com `mask="force"`, onde a QAI reprova; produto, plataforma, baseline, sensor e os `fmask_*`, `aod_green` e
  `water_vapor_cm` como coordenadas no `time`; `attrs["failed"]` e `attrs["journal"]`. Com `like=`, a QAI sempre por
  vizinho mais próximo e a máscara depois do warp; o `boa` com `resampling` (o `"auto"` dá vizinho, por ser inteiro). O
  `temporal_metrics` pede `band=` num cubo de 10 bandas; o `ccdc` e o `regularize_time_series` o leem como está.
- **25d:** `zeit level2` no CLI, uma cena (`.SAFE` ou nome) ou uma série (`--tile --start --end`), que chama o
  `run_series` (sem abrir o cubo) e sai com 1 se alguma cena falhou; `docs/cli.md`; a seção "A whole series" do tutorial,
  com "The same in N calls". Não há changelog no repositório.
- **Testes:** 13 da orquestração, 14 do cubo, 27 da QAI e 18 do CLI, todos com substitutos (sem rede nem `level2` real).
- **Aceite em cena real (2026-11-14):** julho de 2023 do 23LKC, `level2_series(..., dem="glo30")` com 8 threads: 13 cenas
  (as 7 da órbita R081 cobrem só parte do tile e levam 57 a 100 s; as 6 da R038, 188 a 309 s, com o download), nenhuma
  falha, 1884 s ao todo; 11 GiB de produtos (~0,85 GiB por cena) e 4,2 GiB de `.SAFE` guardados (`keep_safe=True`). A
  retomada pulou as 13 em 3 s e deu o mesmo cubo. O `level2` chamado à mão na primeira e na última cena é igual aos
  arquivos da série em todos os valores dos sete produtos; o cubo, numa janela de 1000 x 1000, é igual aos arquivos lidos
  um a um com `qa_mask(qai, "force")` nas 13 datas; e vai direto ao `temporal_metrics(cube, ..., band="NIR")`
  (`benchmarks`: o script ficou fora do repositório). Falta só o `like=` com bilinear sobre o `int16` com fill, nunca visto
  em dado real.

## Fase 26: EOF temporal e correlação defasada (pedido de 2026-11-16) — **Feito** (Z1–Z5)

Duas perguntas sobre um cubo de mapas no tempo: quais poucos padrões espaciais e séries explicam a variabilidade
(`zeit.eof`), e onde, e com que atraso, os pixels seguem uma série condutora (`zeit.lagged_correlation`, com
`zeit.fdr` para o conjunto de testes). Implementadas a partir dos artigos (North et al. 1982; Halko, Martinsson & Tropp
2011; Kaiser 1958; Everson & Sirovich 1995; Bretherton et al. 1999; Benjamini & Hochberg 1995; Wilks 2016), sem copiar
código: o xeofs (MIT) e o eofs (GPL-3) entram só como referência de comparação, pelas saídas. Nada vai para o
THIRD_PARTY_NOTICES.

- **Núcleo (zeit-core):** anomalias (média, climatologia mensal, harmônico, tendência), EOF exata (Gram T x T somada por
  blocos de 4096 pixels) e aleatória (Halko, oversampling 10, 2 passes), resultado idêntico bit a bit para qualquer
  `n_jobs`, mapas, North, varimax com Kaiser, projeção das datas descartadas, correlação defasada (Pearson, Spearman,
  n efetivo, Student t, Sidak) e BH.
- **Python:** `zeit.eof`, `zeit.lagged_correlation`, `zeit.fdr`; API em `docs/api/time-series.md`, tutorial
  `docs/tutorials/eof.md` (figuras de `docs/scripts/make_eof_figures.py`).
- **Z5, comparação (`benchmarks/vs_originals/eof.py`, `correlation.py`, ambiente conda `eofbench`):** contra eofs 2.0.0 e
  xeofs 3.0.4 (variância explicada, mapas, PCs, North e varimax com o `EOFRotator`: 1e-14), e contra xarray, scipy e
  statsmodels (r, pares, melhor defasagem, p, n efetivo, FDR: 1e-12 ou melhor). Tempos num cubo real de EVI (300 meses x
  361 mil pixels): EOF exata 2,8 s (1 thread) e 1,5 s (8) contra 8,4 s (eofs) e 11,4 s (xeofs); correlação com 7
  defasagens de 460 mil pixels 7,2 s e 2,3 s contra 31,5 s do `xr.corr` (só r).
- **O que a comparação mostrou:** o solver aleatório com o padrão (2 passes) erra a variância dos modos fundos em até 7e-4
  num espectro que decai devagar (o EVI real); o `Auto` só usa o exato até 256 datas, e com 300 já usa o aleatório. Com
  `power_iterations=4` o pior erro cai para 3e-4 e com 8 para 2e-5. Considerar subir o limite do `Auto` (a exata custa uma
  passada e um problema de autovalores T x T) ou o padrão para 4 passes.
- **Convenções que diferem dos pacotes:** os mapas do eofs e do xeofs são do dado ponderado, os `units` do Zeit têm o
  peso removido; os sinais deles são arbitrários; os PCs rotacionados do xeofs carregam a variância, os do Zeit têm
  variância 1; o Zeit deixa NaN o mês com menos de 2 valores (`min_per_month`).
- **Janus:** as ferramentas `eof` e `lagged_correlation` e o `corr()` da calculadora seguem o plano do Z1 (fora desta fase).

## Fase 27: o Zeit vira a API Python do Janus (`janus-eo`) (pedido de 2026-11-28)

O Zeit passa a morar no repositório do Janus como a sua API Python: `pip install janus-eo`, `import janus as jn`. O
`zeit-cdts` continua por 12 meses como pacote de transição, sincronizado com o `janus-eo` a cada versão.

**Decisões (2026-11-28):**
- **Nomes:** PyPI `janus-eo` (o `janus` é do aio-libs, o `janus-py` de outro projeto). Import `janus`: colide só com o
  `janus` do aio-libs (uma fila async) no mesmo ambiente; o README avisa e o `janus/__init__.py` dá um erro claro se
  achar o outro instalado. Comando de terminal `jnpy` (o `janus` é o executável do app).
- **Versão:** uma só para o app e a API, a do Janus (workspace `Cargo.toml`); a primeira `janus-eo` é a próxima versão
  do Janus depois da 1.23.1. Uma tag `v*` publica tudo: instalador, wheels, PyPI e GHCR.
- **Versão do `zeit-cdts`:** `4.` seguido da versão do Janus (Janus 1.24.0 → `zeit-cdts 4.1.24.0`, que depende de
  `janus-eo==1.24.0`). Fica sempre acima da 3.10.0, então `pip install -U zeit-cdts` atualiza, e a ordem se mantém
  mesmo quando o Janus mudar de major (PEP 440 aceita quatro segmentos).
- **DOI:** o do Janus (conceito `10.5281/zenodo.24515398`). O registro do Zeit (`10.5281/zenodo.24515400`) fica como
  histórico, com uma última versão que aponta para o Janus (`isPartOf`/`isContinuedBy`).
- **Transição:** 12 meses de `FutureWarning` (o `DeprecationWarning` fica escondido em scripts e notebooks); depois uma
  última versão do `zeit-cdts`, que continua funcionando mas não é mais atualizada.

**O que o levantamento achou (2026-11-28):**
- Zeit: 246 arquivos Python com `import zeit`, ~7.700 ocorrências de "zeit" em `.py`/`.rs`/`.toml`/`.md`; console
  script `zeit = "zeit.cli:main"`; 10 variáveis `ZEIT_*` (`_config.py`, `_cache.py`, `_threads.py`, `_weights.py`,
  `_embeddings.py`, `_gdaltransform.py`, `_plot`); cache em `$XDG_CACHE_HOME/zeit`, `%LOCALAPPDATA%\zeit`,
  `~/.cache/zeit`; configuração em `%APPDATA%\zeit\config.toml`, `~/.config/zeit`; CI `build_wheels.yml`
  (cibuildwheel, trusted publishing em tag `v*`), `tests.yml`, `docs.yml` (mkdocs para o Pages), `containers.yml`
  (GHCR `zeit-cdts`).
- Janus: o app roda `python -c "import zeit, ..."` para checar o ambiente (`janus-app/src/main.rs:668`) e grava cada
  execução como script Python com `import zeit` (`janus-app/src/python.rs`, `scripts.rs`,
  `janus-zeit/src/python/*`); fixtures do `janus-zeit` gravadas com o Zeit Python 2.0.0 (`tests/data/python_calls.json`,
  geradores `tools/zeit_*_fixtures.py`); `zeit-core` vem por git (rev `65767889`) em `janus-zeit`, `janus-embed` e
  `janus-ml`; o `pages.yml` já publica o `site/` do Janus no Pages (um Pages por repositório); sem `pyproject.toml`.

**27a, a troca de nome no repositório do Zeit (sem mudar de lugar):**
- `zeit/` → `janus/`, `zeit._core` → `janus._core` (`setup.py`, `#[pymodule]` em `rust/zeit-py/src/lib.rs`),
  `zeit-cdts` → `janus-eo`, console script `jnpy`. Em lotes, cada um revisado.
- `ZEIT_*` → `JANUS_*`, aceitando os nomes antigos com aviso durante a transição.
- Cache e configuração: pasta nova `janus`; se ela não existir e a antiga existir, usar a antiga (ninguém perde o cache
  de DEM e L1C). Antes, ver se o app já usa uma pasta `janus` nesses lugares, para não misturar.
- **Os metadados gravados em arquivo ficam como estão** (`ZEIT_TIME`, `ZEIT_EMBEDDING`, `ZEIT_EMBEDDING_ENCODING`,
  `"zeit-mnf"`, `"zeit.ai/1"`, `.zeit-level2.json`, `.zeit-complete`, a chave `"zeit"` do protocolo de tiles): são nomes
  de formato, e trocá-los quebraria a leitura de arquivos já gravados, pelo pacote e pelo app.
- User-Agents novos (e o de `_s2fetch.py:26`, que aponta para `sacridini/zeit`, corrigido).
- Aceite: os 125 arquivos de `tests/` passando com `import janus`.

**27b, o pacote de transição `zeit-cdts`:**
- Só uma pasta `zeit/`: um *finder* em `sys.modules` que entrega `janus.*` como `zeit.*` (`import zeit.level2`,
  `zeit._core`, `isinstance` e pickles com nomes `zeit.*` continuam valendo), `FutureWarning` uma vez por sessão, console
  script `zeit` que chama o `jnpy` com o aviso. Wheel `py3-none-any`, sem Rust.
- Aceite: a suíte de `tests/` de antes da 27a (com `import zeit`), sem mudança, passando contra o pacote de transição.

**27c, para o repositório do Janus:**
- Histórico trazido por `git subtree` ou merge de históricos (para o `git blame`), depois: `rust/zeit-core` →
  `crates/zeit-core` (cabe em `members = ["crates/*"]`; o nome do crate pode ficar), `rust/zeit-py` → `crates/janus-py`,
  pacote em `python/janus/`, transição em `python/zeit-shim/`, testes em `python/tests/`.
- A dependência git do `zeit-core` vira `path` nos três crates (senão o Cargo vê dois `zeit-core 1.7.0` e os tipos não
  batem). Risco: o `zeit-core` de hoje não é a rev fixada; os testes do `janus-zeit` (fixtures da 2.0.0) dizem o que
  mudou.
- Risco: o sdist do `janus-eo` tem de compilar sem o app. Testar no começo; se o setuptools-rust complicar, maturin.
- Editions 2021 e 2024 convivem; `faer` e `rayon` já batem; `pyo3` e `numpy` entram sem conflito no lock.

**27d, o CI no Janus:**
- `build.yml` em tag `v*` também monta as wheels (cibuildwheel), a do `zeit-cdts`, e publica no PyPI por trusted
  publishing (cadastrar o publisher do `janus-eo` e mudar o do `zeit-cdts` para o novo repositório e workflow); a
  imagem vai para `ghcr.io/sacridini/janus-eo`.
- Os testes Python (o `tests.yml` do Zeit) filtrados por caminho (`python/**`, `crates/zeit-core/**`,
  `crates/janus-py/**`).
- O `pages.yml` monta o mkdocs dentro do site do Janus (em `/python/`).

**27e, o app:**
- Scripts gravados com `import janus as jn`; a checagem do ambiente aceita `janus` e, na transição, `zeit`.
- `tools/zeit_*_fixtures.py` e `tools/bench_*_vs_zeit.py` para `janus`; os JSON já gravados (`bench/*-vs-zeit.json`,
  `python_calls.json`) ficam como registro.

**27f, o lançamento:**
- `janus-eo` e o app na mesma versão, `zeit-cdts 4.<versão>`; README, `CITATION.cff` (o do Janus) e Zenodo.
- O repositório `zeit-cdts` é **arquivado, não apagado** (as tags antigas do Janus apontam para revs dele); o site
  antigo ganha um aviso com o link novo.
- Nada vai para PyPI, GHCR ou tag sem confirmação do usuário.

## Fase 28: máscara de neve e harmonização entre Landsats nos compostos (pedido de 2026-12-17) — 28a e 28b **Feito** (3.12.0)

Pedido ao montar séries anuais no padrão do LT-GEE (medoid de verão, 1985–2025) para pontos no
planalto tibetano com `build_annual_composites`: duas coisas que o LT-GEE faz e o Zeit não deixa
fazer nos compostos. Nenhuma muda o padrão atual; as duas são opções. Em 2026-12-17 entraram mais
duas, sobre a mesma máscara, vindas da comparação com o FORCE (Fase 29): o buffer em volta da
nuvem e da sombra (28c) e o filtro de ruído do FORCE nas séries do STAC (28d).

**28a, máscara de neve (e de água) opcional:**
- Hoje a máscara do Landsat (24e) tira fill, dilated cloud, cirrus, nuvem e sombra, e deixa neve e
  água claras; o SCL do Sentinel-2 e o Fmask do HLS também. O LT-GEE mascara
  `maskThese = ['cloud', 'shadow', 'snow']` por padrão (e aceita `'water'`). Em montanha, neve
  e gelo entram no medoid e o LandTrendr lê como perda ou ganho.
- Proposta: `mask=` em `build_time_series`, `build_annual_composites` e
  `build_spectral_temporal_metrics`, um conjunto de `"cloud"`, `"shadow"`, `"cirrus"`, `"snow"` e
  `"water"` (padrão: o de hoje, sem `"snow"` nem `"water"`). Os bits por produto: QA_PIXEL bit 5
  (neve) e 7 (água); SCL classe 11 (neve) e 6 (água); Fmask do HLS bit 4 (neve/gelo) e 5 (água).
  Isso também vale para o `apply_cloud_mask` do `zeit.gee.harmonization` e para o `n_clear`, que
  passa a contar só o que sobrou da máscara pedida.
- Testes: QA sintético com cada bit, o `n_clear` e o padrão sem mudança nenhuma.

**28b, harmonização OLI ↔ ETM+ (Roy et al. 2016) antes do composto:**
- O LT-GEE aplica Roy et al. (2016) ao OLI (Landsat 8/9) para levá-lo ao ETM+ antes do medoid.
  Na 1.4 (16c) o Zeit tirou o ajuste sem fonte do GEE e passou a usar o Collection 2 como vem,
  o que o FAQ do Earth Engine recomenda. Continua sendo o padrão, mas falta a opção de reproduzir
  o LT-GEE.
- Proposta: `harmonize=None | "oli_to_etm" | "etm_to_oli"` (com `fit="rma"|"ols"`) em
  `build_time_series` e `build_annual_composites`, e no `get_harmonized_collection` do GEE.
  O ajuste é aplicado em cada cena, na reflectância (depois do scale/offset), antes do medoid,
  porque a cena escolhida depende dele. O sensor vem da coordenada `platform`. A direção
  ETM+ → OLI já existe em `_bandpass.ROY_2016` (`bandpass_adjust(etm=)`); falta a inversa.
- Só coeficientes lidos da fonte (a regra da Fase 16): Roy et al. (2016), Tabela 2, e conferir
  qual reta e qual direção o `ee-LandTrendr.js` (`harmonizationRoy`) usa de fato, para que
  `harmonize="oli_to_etm"` dê o mesmo que o LT-GEE.
- `attrs` grava o que foi feito (`mask`, `harmonized`), e um cubo já harmonizado é recusado de
  novo, como no `bandpass_adjust`.
- Testes: coeficientes contra a tabela publicada, a ida e volta OLI → ETM+ → OLI, só as datas do
  sensor certo ajustadas e o medoid escolhendo sobre os valores ajustados.

**28a e 28b: o que foi feito (3.12.0), e onde fugiu do plano**

- **O LT-GEE de hoje não harmoniza.** A conferência pedida acima, no histórico do
  `eMapR/LT-GEE`: o `harmonizationRoy` existiu até a 0.1 (Collection 1) e saiu no commit
  `5d70f99` (2022-03-31, "added landsat 9"). A 0.2.0, sobre o Collection 2, diz "does NOT use
  the Roy et al. coefficients". A 0.1 usava a reta **RMA ETM+ → OLI** da Tabela 2 invertida,
  `(OLI − itcp·10000) / slope` sobre reflectância × 10000; os números são os do `ROY_2016["rma"]`
  que o Zeit já tinha. Então `harmonize=None` (o padrão) é o LT-GEE atual, e
  `harmonize="oli_to_etm", fit="rma"` é o LT-GEE 0.1.
- **As retas** (`zeit/_bandpass.py`, `roy_2016_lines(direction, fit)`): `etm_to_oli` é o
  `ROY_2016`; `oli_to_etm` com RMA é a inversa exata dele (a RMA é simétrica, e a ida e volta é a
  identidade); `oli_to_etm` com OLS tem tabela própria, `ROY_2016_OLI_TO_ETM_OLS`, lida do LT-GEE
  0.1, onde está comentada ao lado da RMA ("least squares OLI to ETM+"). A Tabela 2 do artigo
  em si não foi aberta (ScienceDirect e a cópia da SDSU recusaram o acesso automático); a OLS
  ETM+ → OLI bate com o tutorial do Earth Engine.
- **`mask=`** (`zeit/cube.py`): `None` é a regra de antes, byte a byte; um conjunto de `"cloud"`,
  `"shadow"`, `"cirrus"`, `"snow"`, `"water"` mascara só essas classes e sempre o sem-dado.
  `("cloud", "shadow", "cirrus")` é igual ao padrão no Landsat e no SCL (testado sobre todas as
  combinações); no Fmask difere só no bit 0, reservado no HLS v2.0. O `n_clear` conta o que sobra.
  No `build_time_series`, `apply_cloud_mask=None` passa a querer dizer "sim, se houver `mask`".
  No BAP, um pixel mascarado como neve ou água não é observação e não baixa a nota dos vizinhos;
  a distância à nuvem vem só das classes de nuvem pedidas.
- **`harmonize=`, `fit=`** nos três construtores do STAC: a reta entra dobrada no scale/offset
  de cada cena (`v·(s·scale) + (s·offset + i)`), então o medoide, a mediana, as STM e o BAP
  veem os valores ajustados sem outra mudança nos blocos. O sensor vem da coordenada `platform`
  ou, sem ela, do id da cena. Só no Landsat C2; HLS e Sentinel-2 são recusados.
  `attrs["mask"]` e `attrs["harmonized"]`; o `bandpass_adjust` recusa um cubo harmonizado.
- **GEE**: `apply_cloud_mask(image, mask=)`, `get_harmonized_collection(..., mask=, harmonize=,
  fit=)` e os dois `download_gee_timeseries*`. A reta de reflectância é aplicada já convertida
  para DN (`DN' = s·DN + (i + c·(s − 1))/k`, com `k = 2,75e-5`, `c = −0,2`), porque a coleção
  guarda DN. O padrão do GEE **não mudou** (bits 3 e 4): um `mask=` explícito usa os bits do
  STAC, mas tornar isso o padrão é a 30a.
- **Tiles**: `stac_tiles` aceita `mask`, `harmonize`, `fit`; `gee_tiles` também, e as chaves só
  entram na receita quando dadas, para não mudar o cache das receitas antigas.
- Testes: `tests/test_cube_mask_harmonize.py` (24) e `tests/test_gee_harmonization.py`.

**28c, buffer configurável em volta da nuvem e da sombra — Feito:**
- **Implementado.** `buffer=` (em metros: número único para todas as classes em `mask=` ou dict por
  classe) em `build_time_series`, `build_annual_composites` (`median`, `medoid`, `bap`) e
  `build_spectral_temporal_metrics`, e aceito em `stac_tiles`. Usa a fórmula de truncamento e o disco
  midpoint-circle do FORCE (`zeit._core.parallax.buffer_batch`, igual a `zeit.buffer_mask`).
  - Helpers em `zeit/_qa.py`: `normalize_buffer`, `buffer_label`, `buffer_radii_px`, `class_mask`,
    `clear_buffered`.
  - No Landsat QA_PIXEL, `cloud` dilata apenas o bit 3 (não o bit 1); no HLS Fmask, apenas o bit 1
    (o bit 2 adjacente continua mascarado e se soma ao `buffer=`).
  - Margem espacial (`da.overlap.map_overlap`, `boundary=0`) só na banda de QA, então as bordas de
    bloco batem bit a bit com o cubo inteiro; `n_clear` e `attrs["buffer"]` refletem o buffer e o BAP
    trata as classes de céu dilatadas como `BAP_CLOUD` para `cloud_distance`.
  - **Otimização (`BufferPlan` + `buffer_cube` + fusão por raio):** `hdist: Vec<u16>` pré-computado uma vez por linha ativa (pulando linhas vazias) + varredura branchless auto-vetorizável `*dst |= d <= b`, além de `buffer_cube` (3D em Rust, pula fatias vazias) e fusão `dilate(A ∪ B) = dilate(A) ∪ dilate(B)` em `clear_buffered` e `_qa_states_buffered`.
  - **Paridade e desempenho vs FORCE 3.11.00 (`force_parallax.py --size 512 --big 2048 --reps 3`):** 0 pixels diferentes nos 9 casos (`r = 1, 2, 3, 5, 7, 12, 15, 30`). Em 2048 × 2048, `r = 30`: FORCE `4119 ms` (1T) / `1158 ms` (4T) vs Zeit **`18 ms`** (1T, **229×**) / **`6 ms`** (4T, **193×**) (antes `772 ms / 194 ms`). Em `clear_buffered` 3D (`60 × 512 × 512`, SCL): uniforme `r = 9` (4 classes fundidas) `2.077 s → 0.142 s` (1T, 14.6×) e `0.452 s → 0.105 s` (6T, 4.3×); multiclasse `30/9/3` `1.872 s → 0.243 s` (1T, 7.7×) e `0.408 s → 0.120 s` (6T, 3.4×).
  - Testes: `tests/test_cube_buffer.py`.

**28c (especificação original):**
- **O problema.** Hoje a máscara não tem buffer nenhum.
  - No Landsat isso pesa pouco: o QA_PIXEL já traz a nuvem dilatada do USGS (bit 1).
  - No Sentinel-2, o SCL do Sen2Cor deixa passar bordas de nuvem e névoa. Isso atinge as classes
    3, 8, 9 e 10 e também a 7 ("não classificado"), que fica como clara e muitas vezes é borda de
    nuvem.
  - O FORCE põe 300 m em volta da nuvem, 90 m da sombra e 30 m da neve (`CLOUD_BUFFER`,
    `SHADOW_BUFFER`, `SNOW_BUFFER` e `CIRRUS_BUFFER` nos `.prm` de Level 2).
- **Proposta.** `buffer=` ao lado do `mask=` da 28a, em `build_time_series`,
  `build_annual_composites` e `build_spectral_temporal_metrics`:
  - um número em metros para todas as classes mascaradas, ou um dicionário por classe
    (`{"cloud": 300, "shadow": 90, "cirrus": 0, "snow": 30}`, os nomes do `mask=`);
  - padrão `None` (sem buffer), que é o de hoje.
- **Os pixels de cada classe por produto:**
  - SCL: nuvem 8 e 9, cirro 10, sombra 3, neve 11;
  - QA_PIXEL: nuvem bit 3, cirro bit 2, sombra bit 4, neve bit 5;
  - Fmask do HLS: cirro bit 0, nuvem bit 1, sombra bit 3, neve bit 4. O bit 2 do HLS ("adjacente")
    já é um buffer: documentar que os dois se somam.
- **A conta.** Cada classe pedida é dilatada pelo seu raio em pixels da grade de saída
  (`round(metros / resolution)`) e entra na máscara.
  - O formato do elemento estruturante (disco ou quadrado) segue o do FORCE: conferir no fonte da
    3.11 (o `buffer_` usado pelo `cloud-ll.c` e pelo `l2ps`) antes de escrever.
  - A dilatação no core fica em Rust, uma só para esta etapa e para a 29i (os buffers do
    `level2`).
- **As bordas dos blocos.** Os compostos e as STM leem e reduzem um bloco espacial por vez, e a
  dilatação precisa de uma margem de `raio` pixels lida do bloco vizinho. Sem ela, nuvem na borda
  de um bloco não estende o buffer para o outro. Ler a QA com essa margem (ou usar o
  `map_overlap` no cubo lazy) e cortar depois. Isso também é um teste.
- **O resto.** `n_clear` conta o que sobra depois do buffer, e o `attrs` grava o `buffer`. No GEE,
  o `apply_cloud_mask` faz o mesmo por `focal_max` no servidor, se for barato.
- **Testes:**
  - QA sintético com uma nuvem de um pixel e o raio esperado para cada classe e cada produto;
  - a nuvem na borda de um bloco dilatada para o vizinho, igual ao cubo inteiro;
  - o padrão `None` sem mudança nenhuma;
  - o mesmo raio do FORCE contra a máscara de um `force-l2ps` na mesma cena, se a 29i já tiver o
    ambiente de referência.

**28d, o filtro de ruído do FORCE nas séries do STAC:** — **Feito** (sem release)
- **Implementado:** `noise=(above, below)` em `build_time_series` (incluindo listas HLS `["hls2-l30", "hls2-s30"]` juntadas antes do filtro), `build_annual_composites` (`median`, `medoid`, `bap`, refletido em `n_clear`) e `build_spectral_temporal_metrics`, mais `stac_tiles` (`STAC_OPTIONS`).
- Ordem de operações: máscara de QA (com `buffer=`) → `zeit._tsa._noise_block_scaled_counts` (`screen_noise_cube_u16`/`f32`/`f64`, zero-copy com `s_t = scale[t] * mult` e `o_t = offset[t] * mult` pré-dobrados por data dentro do bloco L1 de 64 pixels; nodata `0`/`NaN` mapeado para `-9999` e nunca restaurado) → aplicação da máscara final `keep` → índices/composto/STM.
- **Paridade e desempenho vs FORCE 3.11.00 (`force-higher-level`):** **0 pixels diferentes** vs `zeit.screen_noise` e vs FORCE `noise_tss` em `noise-sen2a` (325 × 100 × 100 = 3,25M observações: `removed=98.122, restored=183.744`) tanto no STAC `u16 + scale/offset` (o pré-dobramento eliminou o erro de ULP IEEE-754 de `-0.1` no PB 04.00) quanto no GEE `_filter_dense_stack_noise`; **0 pixels diferentes** vs `screen_noise` em `noise-lnd08` (`removed=86.845, restored=178.377`). Em `tsa-bench` (325 × 500 × 500, `no_power_throttling`): FORCE `2.750 s` (1T) / `0.582 s` (6T) vs Zeit STAC `u16` **`2.737 s`** (1T, 1.00×) / **`0.507 s`** (6T, **1.15×**, antes `2.065 s`) / **`0.436 s`** (8T, **1.33× vs FORCE 6T**); `i16` puro **`2.625 s`** (1T) / **`0.481 s`** (6T) / **`0.406 s`** (8T).
- **Aceite ao vivo (28c + 28d) — Planetary Computer Sentinel-2 L2A (2023, 76 cenas, 20 m, 112 × 110 px no Mato Grosso, 936.320 pixel-observações):**
  - `SCL` padrão: 79,8% claro, contagem média `60,7`, NDVI `p10=0.1469`, `median=0.2102`, `std=0.0664`.
  - `SCL + buffer(300/90/30 m)`: 74,8% claro, contagem média `56,8`, NDVI `p10=0.1491`, `std=0.0645`.
  - `SCL + buffer + noise=(3, 1)` (`build_spectral_temporal_metrics` ponta a ponta igual ao passo a passo manual até 4 casas decimais em `15,1 s`): removeu `21.069` (3,0%) outliers e restaurou `38.233` pixels claros mascarados em excesso → 76,6% claro, contagem média `58,2`, NDVI `p10=0.1507`, `median=0.2109`, `std=0.0634` (ao lado de `zeit.tmask`: 77,9% claro, `p10=0.1534`, `std=0.0628`).
- A banda azul é carregada automaticamente quando não solicitada e removida da saída após o filtro; coleções sem banda azul (ou `noise=` inválido) falham antes de qualquer chamada de rede. `attrs["noise"]` grava `"above=...,below=..."` apenas quando `noise` é fornecido.
- Testes em `tests/test_cube_noise.py` (validação pré-rede, paridade exata com `zeit.screen_noise`, restauração, remoção de pico, nodata nunca restaurado, auto-load/drop do azul, combinação `buffer=` + `noise=`, `noise=None` inalterado e round-trip de `stac_tiles`).
- **A ideia.** A 29a porta o `screen_noise` do FORCE como uma função genérica: uma série com uma
  máscara de válidos entra, uma máscara nova sai. Nada nela é do ARD do FORCE, então serve
  também às séries do Planetary Computer, do Earth Search e do HLS. É a limpeza de nuvem residual
  que o SCL deixa passar, como alternativa ou complemento do `zeit.tmask`.
- **Depende da 29a** (a função e o core) e vem depois da 28c, porque a ordem é a do FORCE:
  máscara da coleção (com o buffer) → filtro de ruído → índices → estatística.
- **Proposta.** `noise=None | (above, below)` (o FORCE usa `(3, 1)`) em `build_time_series`,
  `build_annual_composites` e `build_spectral_temporal_metrics`.
  - O filtro roda dentro do construtor, sobre o bloco cru, enquanto os valores debaixo da máscara
    ainda existem. É o que permite a **restauração** (`below`): ela devolve observações que a
    máscara tirou e que estão dentro do ruído. Com a máscara já aplicada (NaN), só a remoção
    funcionaria.
  - O bloco já tem a série inteira de cada pixel (os compostos e as STM reduzem um bloco espacial
    com todas as datas). No `build_time_series` lazy, o mesmo vale com os blocos de tempo inteiro.
- **O que muda em relação ao ARD.**
  - **A banda azul tem de ser lida** (B02, SR_B2, a do HLS), mesmo que os índices pedidos não a
    usem. É mais uma banda pela rede; dizer isso na documentação do `noise=`.
  - **A escala.** O padrão `arithmetic="force"` da 29a reproduz a divisão inteira do FORCE sobre
    reflectância × 10000 em int16. Os brutos do STAC não estão nessa escala: o Sentinel-2 L2A vem
    com o offset do baseline 04.00, e o Landsat C2 com `0,0000275 · DN − 0,2`. Converter para
    reflectância × 10000 inteira antes do filtro, com o scale e o offset de cada coleção que o
    construtor já conhece. `screen_noise` ganha `scale=` para cubos em float (0 a 1 → × 10000).
  - **Os limiares** 3 e 1 foram escolhidos sobre a reflectância do FORCE. Sobre a do Sen2Cor ou
    do LaSRC o ruído é outro, então documentar que são um ponto de partida e não um valor validado.
- **O resto.** `n_clear` conta depois do filtro. `attrs["noise"]` grava os limiares e o total de
  removidas e restauradas.
- **Testes:**
  - o construtor com `noise=` igual a `screen_noise` chamado à mão sobre os mesmos dados crus e a
    mesma máscara;
  - a restauração funcionando dentro do construtor, num caso sintético com uma observação
    mascarada coerente que volta;
  - o padrão `None` sem mudança nenhuma.
- **Aceite.** Numa área pequena do Sentinel-2 L2A do Planetary Computer: quanto o filtro remove e
  restaura, e a STM com e sem ele ao lado do `tmask`. Não há referência externa para esse caso; a
  igualdade com o FORCE fica na 29a, sobre o ARD.

Se a Fase 27 vier antes, entra no `janus-eo`.

## Fase 29: os `.prm` do FORCE de ponta a ponta no Zeit (pedido de 2026-12-17)

A pergunta foi se um projeto inteiro feito no FORCE 3.11 roda no Zeit. O projeto estuda cidades
alemãs (Berlim e Leipzig) e tem seis arquivos de parâmetros:

- um `force-l2ps`: Level 2 com atmosfera, AOD, adjacência, BRDF e ImproPhe 20→10 m, recortado na
  grade GLANCE7 em tiles de 30 km. Tem `FILE_DEM = NULL`, então na prática não corrige o relevo;
- cinco TSA sobre o cubo ARD alemão já pronto (EPSG:3035, ETRS89-LAEA, tiles `X0069_Y0042`,
  lista de tiles num `.til`):
  - Landsat 8 NIR com a média mensal (FBM), sem interpolação;
  - Sentinel-2 A/B a 10 m: NDVI, EVI, NBR e TC-BRIGHT/GREEN/WET, depois SAVI, NDWI, NBR e NDMI,
    com a série bruta (TSS) e a interpolada por RBF a cada 16 dias (TSI);
  - EVI com RBF e as métricas polares DEM DSS DPS DES LGS VPS VGA VGV IGS, mais PCT, a tendência
    delas (TRO) e o CAT (CAO);
  - EVI com RBF e as médias por ano, trimestre e mês (FBY, FBQ, FBM).

  Todos usam o `SCREEN_QAI` padrão, `ABOVE_NOISE = 3` e `BELOW_NOISE = 1`.

Os TSA leem o ARD pronto, não a saída do `l2ps`. Por isso o trabalho se divide em duas partes:

- **parte A:** os TSA, que bastam para quem já tem ARD do FORCE;
- **parte B:** o Level 2, só se o ARD também tiver de sair do Zeit.

### O que já está no Zeit

Da Fase 23, conferidos contra o FORCE:

- a máscara pela QAI (`qa_rule="force"`, a lista padrão);
- os índices (`zeit.indices`): o EVI e o SAVI com as mesmas constantes do `index_resistance`
  (2,5 / 6 / 7,5 / 1 e 1,5 / 1 / 0 / 0,5), o NDWI de McFeeters (verde e NIR) e o NDMI (NIR e
  SWIR1), como no `indices.json`;
- o TC de Crist (`tasseled_cap`);
- a RBF (`interpolate`);
- as médias por período (`temporal_metrics(by=)`). O FORCE tira os folds da TSI (`fold-hl.c`),
  e sem interpolação a TSI é a própria série;
- as 39 métricas polares (`polar_metrics`);
- a tendência e o CAT (`linear_trend`, `cat`).

Da Fase 25: o Level 2 do Sentinel-2 em lote, com retomada.

Um ponto pede atenção: **todas as comparações da 23a rodaram com o filtro de ruído desligado**
(`force_tsa.sh:61-63`: `ABOVE_NOISE=0 BELOW_NOISE=0`). Com os `.prm` deste projeto, o filtro muda
quais observações entram, e tudo o que vem depois muda junto.

### O que falta

- **Parte A:**
  - o filtro de ruído;
  - a lista de flags configurável no `qa_mask(..., "force")`;
  - um leitor do cubo ARD do FORCE;
  - o PCT;
  - a saída no formato do FORCE;
  - um executor do `.prm` de TSA.
- **Parte B:**
  - uma grade de datacube genérica, com o recorte em tiles;
  - os parâmetros de máscara do `level2`;
  - o Level 2 do Landsat (L1 → BOA).

### Regras da fase

- **Port direto**, como na 23: o código destas etapas (`quality-hl.c`, `polar-hl.c`, `tsa-hl.c`,
  `cube-cl.c`) é do próprio Frantz (GPL-3.0-or-later). Leva o copyright no cabeçalho e uma linha no
  `THIRD_PARTY_NOTICES.md`. As definições das grades GLANCE e Equi7 continuam de fora até a
  licença ser conferida.
- **O cálculo vai para o core** (`rust/zeit-core/src/tsa/`, com o binding em
  `rust/zeit-py/src/tsa.rs`), para o Janus ligar direto.
- **Saída em float32**, como no resto do TSA do Zeit. O int16 truncado do FORCE só aparece no
  escritor (29e).
- **As funções que juntam etapas** (29c, 29f) seguem a regra da 25: são feitas só das funções
  públicas, e o resultado é igual, bit a bit, ao das chamadas uma a uma. Isso é um teste.

### Parte A: o TSA

**29a, o filtro de ruído (`ABOVE_NOISE` / `BELOW_NOISE`).** Port do `screen_noise`
(`quality-hl.c:156-360`), chamado no `tasks-hl.c:153-166` logo depois do `screen_qai`. Só roda com
entrada ARD ou QAI, não quando a entrada já é um índice. O que o fonte faz:

- **Os dados.** Roda sobre a banda 0 da ARD, a azul ("use shortest wavelength"), em int16 × 10000,
  antes de qualquer índice. A máscara que sai vale para todas as bandas e todos os índices.
- **O tempo.** Usa o `ce` do FORCE: `ano*365 + doy`, sem anos bissextos (`date-cl.c:249-263`).
- **A remoção, por pixel.**
  - Cada observação válida que tem uma vizinha válida de cada lado gera um resíduo: o módulo da
    diferença entre ela e a reta que liga as duas vizinhas. A primeira e a última nunca são o
    meio.
  - Nas pontas: no primeiro trio, se `|E − D| > |M − D|` (esquerda, meio e direita), a candidata
    passa a ser a da esquerda, isto é, a primeira observação. O mesmo vale para a última, à
    direita.
  - O ruído é o RMS dos resíduos. Se o maior resíduo dividido pelo ruído passa de `above`, a
    candidata desse resíduo sai da série. Repete enquanto passar e houver mais de 2 resíduos.
- **A restauração.**
  - Volta para a série a observação que a QAI tirou, que não é nodata e que o filtro não removeu,
    quando o resíduo dela contra as vizinhas válidas, dividido pelo último ruído calculado, fica
    abaixo de `below`. A primeira e a última nunca voltam.
  - Isso **devolve observações que a QAI marcou como nuvem, sombra etc.** Logo, o valor debaixo da
    máscara tem de chegar ao filtro: não pode virar NaN antes. Isso decide o desenho da 29c.
- **Quando não roda.** `above = below = 0` desliga o filtro, `nt < 3` também. Se o ruído nunca
  foi calculado, nada é restaurado.
- **Aritmética.** `dat` é `short` e `ce` é `int`, então a inclinação
  `(D − E) / (ce_D − ce_E)` é **divisão inteira**, truncada para zero. O resíduo e a soma dos
  quadrados são `float`, e as pontas usam o `fabs` de inteiros.
- **Um defeito.** Com `ce_D == ce_E`, o FORCE usa `|M − (D − E)/2|`. O certo seria `(D + E)/2`.
- **Decisão sobre o padrão.**
  - O filtro não tem artigo próprio: a referência é o FORCE, e os limiares 3 e 1 foram escolhidos
    sobre ele. Por isso o padrão reproduz o FORCE literalmente, com a divisão inteira e o `/2`.
  - `arithmetic="float"` dá a inclinação em float e a média `(D + E)/2`, para quem quiser o filtro
    "limpo". A diferença fica documentada.
- **API.** `zeit.screen_noise(data, valid, *, above=3, below=1, band="blue", scale=None,
  dates=None, arithmetic="force", chunks=None, n_jobs=-1)`.
  - `data` é a ARD `(time, band, y, x)` ou uma banda só.
  - `valid` é a máscara da QAI (`qa_mask(qai, "force")`, `True` = usável).
  - Devolve a nova máscara booleana `(time, y, x)`. Nos `attrs` ficam as contagens de removidas e
    restauradas.
  - Core em `rust/zeit-core/src/tsa/noise.rs`.
  - A função não supõe o ARD do FORCE. A banda é escolhida pelo papel (`"blue"`, `B02`, `SR_B2`),
    como no `compute_indices`, e `scale=` leva um cubo em float à escala × 10000 que a aritmética
    do FORCE pressupõe. O uso dentro dos construtores do STAC (Planetary Computer, Earth Search,
    HLS) é a 28d.
- **Testes** (`tests/test_tsa_noise.py`):
  - séries feitas à mão: um pico removido, um vale removido, uma observação mascarada e coerente
    restaurada, as duas pontas, os dois limiares em 0 (identidade), `nt < 3`, o mesmo dia
    (`ce_D == ce_E`), o 31 de dezembro de ano bissexto no `ce` do FORCE e o nodata nunca
    restaurado;
  - um port literal em Python do C como oráculo, em séries aleatórias;
  - **contra o FORCE:** o `force_tsa.sh` com `ABOVE_NOISE=3 BELOW_NOISE=1`, comparando a TSS. A
    meta é o mesmo conjunto de observações em 100% dos pixels, e depois a TSI, os folds e o POL
    iguais ou ±1, como na 23a.
- **Tempo:** medir contra o estágio de cálculo do FORCE com 1 e 6 threads, como na 23a.

**29a: o que foi feito (2026-12-18, sem release)**

- `zeit.screen_noise` em `zeit/_tsa.py`, com o núcleo em `rust/zeit-core/src/tsa/noise.rs`
  (`Arithmetic::Force | Float`) e o binding `zeit._core.tsa.screen_noise_batch`. A API é a proposta acima.
- **Igual ao C do FORCE em 20000 de 20000 séries** (3 a 80 datas, com nuvens, picos, buracos,
  nodata, datas repetidas e dias bissextos; o filtro mudou 16973 delas).
  - O harness `benchmarks/vs_originals/force_noise/` compila as linhas 156-372 do `quality-hl.c` da
    3.11.00 como estão, atrás de shims (gcc 13.3 no WSL, 1 thread).
  - As máscaras dele em 2000 séries ficam em `tests/data/force_noise_c.npz`, então a igualdade
    fica no CI sem WSL.
- **O que se conferiu no fonte:**
  - `ce = ano*365 + doy` sem bissexto (`date-cl.c:249-264`): o 29 de fevereiro e o 1º de março
    caem no dia 60;
  - `ABOVE_NOISE` e `BELOW_NOISE` são `float` (`param-hl.h:70-71`), daí a comparação em f32;
  - com `above = 0` e `below > 0`, o laço remove até sobrarem 2 resíduos;
  - numa série sem nenhum ruído (o último ruído é 0) nada é restaurado.
- `band=` aceita uma posição, um nome ou o papel (`"blue"` → `B02`, `SR_B2`). Um cubo de uma
  banda que não é a azul é recusado, em vez de lido no lugar dela.
- **Na cadeia, contra o `force-higher-level` 3.11.00** (`force_tsa.sh` com `NOISE=1`,
  `force_tsa.py --part noise`). O cubo sintético é de 100 × 100 pixels e 325 datas, gerado com
  `--noise-cases`: picos e vales que a QAI deixa passar, e observações coerentes que ela marca.
  Resultados, no Sentinel-2A e no Landsat 8:
  - a TSS tem o mesmo conjunto de observações em 100% dos pixels;
  - as removidas e as restauradas são iguais às do FORCE;
  - a TSI e os folds ficam iguais ou ±1;
  - o POL sobre a TSI do FORCE sai 100% igual.

  Está em `docs/benchmarks/vs-originals.md`.
- **Achado: o filtro do FORCE não lê sempre a banda azul.**
  - O filtro lê a banda 0 das bandas carregadas, e o FORCE carrega só as que os índices usam
    (`remove_unused_bands`, `index-parse-hl.c:228-264`).
  - Então a banda lida é a de menor comprimento de onda entre as usadas: o vermelho com
    `INDEX = NDVI`, o NIR com `INDEX = NIR`, e o azul só com EVI, TC ou `BLUE`.
  - O Zeit lendo o azul de uma execução NDVI do FORCE acerta 0,7% dos pixels.
  - **A 29c e a 29f têm de escolher a banda assim.** A docstring e as docs já dizem isso.
- **Tempo** (500 × 500 pixels, 325 datas): o FORCE gasta 2,75 s (1 thread) e 0,58 s (6) no filtro;
  o Zeit, 3,74 s e 1,08 s.
  - O núcleo sozinho leva 3,23 s e 0,58 s.
  - O wrapper soma cerca de 0,5 s com a conversão para int16 e as transposições de `(time, pixel)`
    para séries e de volta.
  - **Resolvido em 7a5a804.** O núcleo passou a ler o layout `(time, pixel)` direto, em blocos de
    64 pixels, e o resíduo é calculado em i32, o `int` do próprio C.
  - Tempos novos: 2,63 s (1 thread), 0,48 s (6) e 0,38 s (8), com as mesmas máscaras.

**29b, as flags da QAI configuráveis.** `qa_mask(qai, "force", flags=None)`. `None` mantém a
lista padrão de hoje (0x31F). Uma lista usa os nomes do `SCREEN_QAI`, na lógica do
`use_this_pixel` (`quality-hl.c:42-66`):

- NODATA, CLOUD_BUFFER, CLOUD_OPAQUE, CLOUD_CIRRUS, CLOUD_SHADOW, SNOW, WATER;
- AOD_FILL, AOD_HIGH, AOD_INT;
- SUBZERO, SATURATION, SUN_LOW;
- ILLUMIN_NONE, ILLUMIN_POOR, ILLUMIN_LOW, SLOPED, WVP_NONE.

O `load_raster(qa_rule="force")` ganha o mesmo `qa_flags=`. Testes: cada flag num código feito à
mão, e a lista padrão igual à regra de hoje. Estes `.prm` não precisam disso; entra porque é
pequeno e porque o executor da 29f tem de aceitar qualquer `SCREEN_QAI`.

**29b: o que foi feito (2026-12-18, sem release)**

- `qa_mask(qai, "force", flags=)` e `load_raster(..., qa_rule="force", qa_flags=)` aceitam uma
  lista de nomes ou uma string, como a linha do `.prm`.
- **Os campos de 2 bits.** Nuvem (bits 1-2), aerossol (6-7) e iluminação (11-12) são campos de 2
  bits com estados, e não bits soltos (`enum-cl.h:106-109`, `quality-hl.c:44-63`). Por isso
  `CLOUD_OPAQUE` sozinho não mascara o buffer nem o cirro.
- **Os testes** (`tests/test_qa_force_flags.py`, 36):
  - a lista padrão é igual a `flags=None` (`& 0x31F`) nos 65536 códigos;
  - `flags=` com outra regra é um erro.

**29c, o leitor do cubo ARD do FORCE.** `zeit.load_force_ard(root, *, tiles=None, sensors=None,
start=None, end=None, doy=None, bands=None, flags=None, above_noise=0, below_noise=0,
mosaic=True, chunks="auto")`.

- **A grade.** Vem do `datacube-definition.prj` da raiz, que o `cube-cl.c` escreve: projeção WKT,
  `ORIGIN_GEO_X/Y`, `ORIGIN_MAP_X/Y`, `TILE_SIZE_X/Y`. A grade é lida, não suposta.
- **Os tiles.** Uma lista (`["X0069_Y0042", ...]`), um caminho de `.til` (a primeira linha é a
  contagem) ou as faixas `X_TILE_RANGE`/`Y_TILE_RANGE`. Com `mosaic=True`, os tiles vizinhos
  formam um cubo só na mesma grade, sem reamostrar. Senão, sai um cubo por tile.
- **Os arquivos.** O FORCE busca `<AAAAMMDD>_LEVEL2_<SENSOR>_BOA.tif` com a `QAI.tif` ao lado
  (`read-ard-hl.c:363-367`, por substring). As bandas por sensor vêm do `sensors.json` do FORCE:
  - LND04 a LND09: BLUE GREEN RED NIR SWIR1 SWIR2;
  - SEN2A/B: BLUE GREEN RED REDEDGE1 REDEDGE2 REDEDGE3 BROADNIR NIR SWIR1 SWIR2.

  Sensores com bandas diferentes no mesmo cubo ficam com as bandas comuns. As tabelas são geradas
  do fonte e conferidas por checksum, como as da 23c.
- **As datas.** Duas observações do mesmo dia (sensores diferentes) ficam como duas, como no
  FORCE. Antes de começar, conferir que `interpolate`, `temporal_metrics` e `polar_metrics`
  aceitam datas repetidas ("must not decrease" sugere que sim).
- **A ordem**, que o filtro da 29a impõe: lê a BOA crua → `qa_mask` com as `flags` →
  `screen_noise` sobre a banda crua → só então NaN onde a máscara final reprova.
- **A banda do filtro** é a de menor comprimento de onda entre as bandas lidas, como o FORCE faz
  (ver "29a: o que foi feito"). Um `noise_band=` permite escolhê-la; a 29f a tira dos índices do
  `.prm`.
- **O retorno.** Cubo lazy `(time, band, y, x)` em float32, reflectância × 10000. O sensor fica
  como coordenada do `time`. Nos `attrs` ficam a grade, os tiles e as contagens do filtro.
- **Testes:**
  - o cubo sintético do `force_tsa_cube.py` (Sentinel-2A e `--sensor LND08`);
  - o `.til`, as faixas de tile e o mosaico de 2 × 2 tiles igual aos tiles lidos um a um;
  - o filtro dentro do leitor igual a `screen_noise` chamado à mão;
  - SEN2A + SEN2B no mesmo dia.

**29c: o que foi feito (2026-12-18, sem release)**

- `zeit.load_force_ard` em `zeit/_force_ard.py`.
  - Além do proposto, aceita `x_tiles=`/`y_tiles=` e `ignore_landsat7_after=` (o
    `DATE_IGNORE_LANDSAT_7`).
  - `chunks=None` lê na hora e grava as contagens do filtro.
- **O que se conferiu no fonte:**
  - o `datacube-definition.prj` tem 7 linhas `TAG = valor` (`cube-cl.c:255-261` e `:359-380`); uma
    tag que falta é um erro;
  - o `.til` tem a contagem na primeira linha e os caracteres `[1:5]` e `[7:11]` de cada tile
    (`tile-cl.c:40-85`);
  - a lista de tiles se cruza com as faixas;
  - os arquivos vêm do `list_ard`: a extensão, `BOA` e o sensor por substring, a data nos 8
    primeiros caracteres, e a ordem do `alphasort` (`SEN2A` antes de `SEN2B` no mesmo dia, como
    duas observações);
  - o `DOY_RANGE` com `min ≥ max` dá a volta no ano, e `min == max` deixa o ano inteiro: um defeito
    do FORCE, reproduzido e documentado;
  - as bandas comuns seguem a ordem do primeiro sensor;
  - a tabela de bandas é conferida contra o `misc/runtime-data/sensors.json` do FORCE quando ele
    existe.
- **A banda do filtro** é a primeira, na ordem do sensor, entre as lidas; `noise_band=` pode pedir
  uma banda fora de `bands`, que é lida e descartada.
- **Datas repetidas:** `interpolate` (todos os métodos), `temporal_metrics` e
  `interpolate` → `polar_metrics` aceitam.
- **Contra o `force-higher-level`:** a parte `noise` do `force_tsa.py` passou a ler pelo
  `load_force_ard`.
  - A TSS dele é igual, observação por observação, à cadeia feita à mão.
  - O conjunto de observações é o mesmo do FORCE em 100% dos pixels, no Sentinel-2A e no
    Landsat 8, com `bands=["RED","NIR"]` e com o azul.
- **Ficou de fora:**
  - o Sentinel-1 e o `SPECTRAL_ADJUST` no leitor (o `spectral_adjust` é chamado depois);
  - um cubo real maior que 100 × 100 pixels.

**29d, o PCT.** `zeit.polar_coordinates(tsi, *, dates=None, band=None, chunks=None,
n_jobs=-1)`. Devolve `(component=["x", "y"], time, y, x)`, os produtos PCX e PCY do FORCE.

- A conta (`polar-hl.c:395-420`):
  - os buracos da TSI se preenchem pela reta entre os vizinhos válidos (constante nas pontas);
  - os negativos viram 0;
  - `r = doy/365 · 2π`, com o doy da data da TSI;
  - `x = v·cos r`, `y = v·sin r` (`polar_coords`, linhas 67-79).
- O `polar.rs` já calcula isso por dentro: é expor, não refazer.
- O FORCE escreve `(short)`. No Zeit sai em float, e o truncamento fica para a 29e.
- Testes: contra o PCX/PCY do FORCE no cubo sintético (`OUTPUT_PCT=TRUE`), igual ou ±1.

**29d: o que foi feito (2026-12-18, sem release)**

- `zeit.polar_coordinates(tsi, ...)` devolve `(component=["x","y"], time, y, x)` em float32, no
  layout do `polar_metrics`.
- O preenchimento das lacunas do `polar.rs` virou a função `fill_gaps`, a mesma das métricas polares.
- **O que se conferiu no fonte** (`polar-hl.c:371-425`):
  - os buracos se preenchem pela reta em `ce`, com o vizinho nas pontas;
  - os negativos viram 0 depois da reta;
  - `r = doy/365·2π` sobre o doy de calendário, sem o `POL_START` (este só entra nas métricas).
- **Contra o `force-higher-level`** (as configurações `rbf_pct` e `moving_pct`, com a parte `pct` do
  `force_tsa.py`):
  - sobre a TSI do FORCE: 100% igual depois do truncamento;
  - sobre a TSI do Zeit: 99,990% igual e 100% em ±1, porque o ±1 vem da TSI.
- **Dois achados para a 29e e a 29f:**
  - **Um defeito do FORCE: com `OUTPUT_PCT` sozinho, o PCX e o PCY saem todos 0.** O `polar_ts`
    retorna cedo (336-339) quando não há `OUTPUT_POL`, `OUTPUT_TRO` nem `OUTPUT_CAO`
    (`tsa-hl.c:325`). O executor da 29f calcula os valores certos e avisa da diferença.
  - Um pixel sem nenhum valor sai 0 no FORCE e NaN no Zeit. O escritor da 29e grava esse pixel como
    o FORCE grava.

**29e, a saída no formato do FORCE.** `zeit.save_force_tsa(product, root, *, tile, index,
sensors, date_range, doy_range, name)`.

- Escreve `<root>/X####_Y####/<AAAAMMDD>-<AAAAMMDD>_<DDD>-<DDD>_HL_TSA_<ALVO>_<ÍNDICE>_<PRODUTO>.tif`
  (`tsa-hl.c:866-870`).
- `<ALVO>` é o nome que o FORCE dá ao conjunto de sensores (`sen.target`, `sensor-hl.c`; conferir
  o nome para SEN2A+SEN2B e para Landsat).
- Os produtos: TSS, TSI, FBY/FBQ/FBM/FBW/FBD, `<MÉTRICA>-POL`, `<MÉTRICA>-TRO`, `<MÉTRICA>-CAO`,
  PCX, PCY e os demais que a 23a já calcula.
- Int16 truncado como o FORCE (`(short)`), nodata -9999, e as descrições das bandas (datas, anos,
  métricas) como as dele.
- Serve a quem tem scripts que leem a saída do FORCE pelo nome. O padrão do Zeit continua o
  `save_raster` em float.
- Teste: ler um produto do FORCE e o do Zeit pelo mesmo nome e comparar os valores e as
  descrições das bandas.

**29e: o que foi feito (2026-12-18, sem release)**

- `zeit.save_force_tsa(product, root, *, name, index, sensors, target, date_range, doy_range,
  grid, tiles, metric, series, ...)` em `zeit/_force_tsa_io.py`.
  - Escreve TSS, TSI, STM, os folds FB*, TR*, CA*, POL, TRO, CAO, PCX e PCY nos tiles da grade.
  - Usa o nome do `tsa-hl.c:866-870`.
  - O alvo vem do `TARGET_SENSOR`, que o FORCE não deduz: SEN2L, LNDLG e MODIS por padrão, e senão
    `target=`.
- **O formato do GeoTIFF:** int16 com nodata -9999, ZSTD com PREDICTOR=2, BIGTIFF e blocos de 256.
- **O `(short)` do FORCE:**
  - trunca para zero e dá a volta nos 16 bits, sem saturar; o Zeit avisa quantos valores deram a
    volta;
  - SKW e KRT vão × 1000 e são limitados a ±30000;
  - o RNG e o IQR saem dos valores já truncados;
  - o RSQ vai × 10000;
  - o `(short)NaN` vira 0 onde o pixel tem os outros valores.
- **Descrições e metadados de banda** (domínio `FORCE`) são iguais aos do FORCE.
- **Contra o `force-higher-level`** (a configuração `noise_writer`, com os 137 arquivos de cada
  sensor e a parte `writer` do `force_tsa.py`), abrindo cada arquivo pelo mesmo nome:
  - a estrutura, as descrições e os metadados de banda são iguais em 25 de 25 grupos;
  - os valores ficam iguais ou ±1;
  - há duas exceções, explicadas e contadas à parte:
    - o CAO das 9 métricas de data, que o `in_ce` do FORCE reescala;
    - o LOSS, onde um offset que difere em 1 muda a divisão.
- **Achado: o `zeit.interpolate` público anda em dias reais, e o FORCE no calendário de 365 dias.**
  - No FORCE, o 29 de fevereiro e o 1º de março são o mesmo dia. Depois de um 29 de fevereiro, as
    datas e os valores da TSI do Zeit se afastam dos do FORCE: só 50 de 114 datas coincidem no
    cubo de 2018 a 2022.
  - As comparações da 23a e as daqui usaram o núcleo com o `ce` do FORCE, e por isso não viram
    isso.
  - O `polar_metrics` também exige um passo regular em dias reais.
  - Isso é a 29e½, abaixo.

**29e½, o calendário do FORCE na interpolação e nas métricas polares.**
- **API:** `interpolate(..., calendar="standard" | "force")` e o mesmo em `polar_metrics` e
  `polar_coordinates`.
  - Com `"force"`, os passos são contados no `ce` do FORCE (`ano*365 + doy`, sem 29 de fevereiro).
  - Os rótulos de data são os que o FORCE escreve.
  - O padrão `"standard"` não muda nada.
- **Aceite:** a TSI pública com `calendar="force"` igual (ou ±1, o arredondamento do RBF) à do
  FORCE em todas as 114 datas. O POL sai sobre essa TSI. A parte `writer` passa a usar a função
  pública no lugar do núcleo.
- O executor da 29f usa `calendar="force"`.

**29e½: o que foi feito (2026-12-18, sem release)**

- `interpolate(..., period=None, calendar="standard" | "force")`, `polar_metrics(..., calendar=None)`
  e `polar_coordinates(..., calendar=None)`.
  - Com `"force"`, os dias e a grade estão no `ce` (`tsa-hl.c:489` e `:943`).
  - Os rótulos seguem o `ce2date` (`date-cl.c:275-291`), então nunca caem num 29 de fevereiro.
  - O período do harmônico passa a 365, como o FORCE (`interpolate-hl.c:580-666`).
  - O `attrs["calendar"]` leva o modo da TSI ao `polar_metrics`.
  - O núcleo não mudou.
- Os folds (`fold-hl.c`) já casavam pelo doy de 365 dias.
- **Contra o `force-higher-level`, pela função pública:**
  - a TSI tem 114 de 114 datas com os rótulos do FORCE (eram 50) e fica igual ou ±1;
  - o `interp`, o `polar`, o `pct`, o `noise` e o `writer` ficam iguais ou ±1, com os números de
    antes.
- **Achado: o float32 antes do truncamento.** Uma TSI em float32 deixa o `polar_metrics` em float32,
  que arredonda 4999,99999 para 5000 antes do truncamento do FORCE. Isso dá ±1 em cerca de 0,7% do
  VGM, e o erro passa para o TRO e o CAO. **A 29f calcula em float64 o que vai ser truncado.** A
  docstring avisa.

**29f, o executor do `.prm` de TSA.** `zeit.force_tsa(prm, *, n_jobs=8)` e `zeit force-tsa
arquivo.prm` no CLI. Dá para rodar os cinco arquivos como estão. A cola é difícil, como na 25:

- um tile de 30 km a 10 m são 3000 × 3000 pixels × centenas de datas × 10 bandas;
- são dezenas de produtos;
- os lotes levam horas, então a retomada tem de existir.

O desenho:

- **A leitura.** Lê o bloco `++PARAM_TSA_START++ ... ++PARAM_TSA_END++`.
- **O que recusa.** Todo parâmetro com valor fora do padrão e sem suporte é **recusado antes de
  começar**, com a lista do que falta. Exemplos: `FILE_PYTHON`, `REDUCE_PSF`, `USE_L2_IMPROPHE`,
  `OUTPUT_NRT` e o SMA com `FILE_ENDMEM`. `NTHREAD_*` vira `n_jobs`. Nenhum parâmetro é ignorado em
  silêncio.
- **As chaves antigas.** Estes `.prm` são de uma versão anterior à 3.11. Catorze chaves deles não
  existem no `param-hl.c` da 3.11.00:
  - `BLOCK_SIZE`;
  - `LSP` e os `LSP_*`;
  - `STANDARDIZE_LSP`;
  - `OUTPUT_LSP`, `OUTPUT_SPL`, `OUTPUT_TRP`, `OUTPUT_CAP`.

  Foram conferidas uma a uma contra o fonte em 2026-12-17. O executor as aceita só desligadas
  (`OUTPUT_* = FALSE`), com um aviso que diz que são de uma versão antiga e não têm efeito. Uma
  delas ligada é recusada: o LSP do SPLITS não está na 3.11 nem no Zeit.
- **O que aceita.**
  - `DIR_LOWER`, `DIR_HIGHER`, `FILE_TILE`, `X/Y_TILE_RANGE`, `SENSORS`, `SPECTRAL_ADJUST`
    (`spectral_adjust`), `SCREEN_QAI`, `ABOVE/BELOW_NOISE`, `DATE_RANGE`, `DOY_RANGE` e `INDEX`
    (índices, TC, banda);
  - `STANDARDIZE_*`, `OUTPUT_TSS`, `INTERPOLATE` e os parâmetros dele, `INT_DAY`, `OUTPUT_TSI`,
    `OUTPUT_STM`/`STM`, `FOLD_TYPE` e `OUTPUT_FB*`;
  - `OUTPUT_TR*`/`OUTPUT_CA*`, os `POL_*`, `OUTPUT_PCT`/`POL`/`TRO`/`CAO`, `TREND_*` e
    `CHANGE_PENALTY`.
- **A execução.** Por tile e por bloco, como no FORCE: leitor (29c) → índice → TSS → interpolação
  → TSI → folds/STM → POL/PCT → tendência/CAT → escritor (29e). Um marcador por tile, como no
  `run_tiles` e no `level2_series`, e um tile que falha não para o lote.
- **Testes:**
  - o executor igual às chamadas uma a uma num tile sintético;
  - cada parâmetro sem suporte recusado com o nome;
  - a retomada depois de uma falha no meio.

**29f: o que foi feito (2026-12-19, sem release)**

- A parte 1 (`read_force_prm`, `plan_force_tsa`) está na a5c2911. A parte 2 é o executor:
  - `zeit.force_tsa(prm, *, n_jobs=8, tiles=, overwrite=, dry_run=, block_size=, max_memory=,
    max_open_files=)` e `zeit force-tsa arquivo.prm [--jobs --tiles --overwrite --dry-run]`;
  - duas primitivas públicas: `zeit.force_index` (a aritmética de 16 bits do
    `index-compute-hl.c`) e `zeit.force_nrt`.
- **A execução.** Um tile por vez. Dentro dele, blocos de linhas e colunas: o `CHUNK_SIZE`
  arredondado para 256, reduzido até caber na memória. O resultado não depende do bloco (há teste).
- **A escrita.** O `TileSink` do `_force_tsa_io` grava cada produto janela a janela, com o mesmo
  código do `save_force_tsa`. Os arquivos ficam como `<nome>.part` e só são renomeados quando o
  tile termina.
- **A retomada.** Um marcador `.zeit-force-tsa-<hash>.json` por tile; o hash ignora as chaves que
  não mudam o resultado. Um tile que falha não deixa nada e não para o lote (`READ_ERROR_PRIMARY =
  STOP` para). `FAIL_IF_EMPTY` vale.
- **O que o FORCE faz e as chamadas simples não:** o int16 entre as etapas, os períodos dos folds
  que o `DOY_RANGE` cobre, um ano por ano do `DATE_RANGE` no POL e as datas do POL em dias contínuos
  para o TRO e o CAO.
- **Contra o `force-higher-level`** (`benchmarks/vs_originals/force_tsa_run.py`): os 45 `.prm` que
  o FORCE 3.11.00 rodou nas partes anteriores (35 do cubo padrão e 10 do filtro de ruído, SEN2A e
  LND08), com só os caminhos trocados.
  - São 1.401 arquivos e 481,4 milhões de valores. Todo arquivo do FORCE está na pasta do Zeit com
    a mesma estrutura, e todo valor é igual ou fica a ±1, ou é uma diferença conhecida.
  - **O script separa as diferenças pixel a pixel:**
    - a propagação do ±1 da RBF: pixels em que uma banda do TSI difere por 1, de 97 a 190 em
      10.000; são 365.232 valores;
    - a estação que o FORCE não acha: ele grava 0, o Zeit sem dado, e o TRO e o CAO do FORCE
      ajustam sobre esses zeros; são 20,4 milhões de valores, quase todos nas execuções com
      `DATE_RANGE` fora de 1º de janeiro;
    - as diferenças de propósito de antes: o `in_ce` (5,6 milhões), o `LOSS`, o `CHANGE_PENALTY`,
      o `DPV` e o harmônico;
    - um valor a 1 do FORCE que cai em -9999 conta como a ±1.
  - Um valor de um lado só que não se explica agora também falha.
- **Achados corrigidos pela comparação:**
  - o STD, o SKW e o KRT de um período com **um** valor são 0/0 no FORCE, e o `(short)` grava 0;
    o executor gravava sem dado (1.140.000 valores do FBD). Agora ele calcula a contagem junto e
    grava 0 ali, como o FORCE (`fold-hl.c`, `stats-cl.c`);
  - o `PCT_GAIN` de uma tendência sem ajuste ficava 0, e agora é sem dado (no TRO e no CAO);
  - o leitor ganhou `inline_array=True` no `from_array` do dask: sem ele, a fusão do dask entregou
    os dados de uma data a outra (dask 2026.7.1, dependia do hash seed).
- **O tempo.** Num tile de 100 × 100, o `zeit.force_tsa` leva de 4,4 a 5,4 s, contra 0,8 a 2,7 s do
  `force-higher-level` inteiro. É um custo fixo do leitor: o `load_force_ard` abre os 650 arquivos
  para montar o cubo (~2 s) e depois os lê de novo no bloco. Num tile de 3000 × 3000 pesa pouco.
  **Melhoria possível:** abrir só o primeiro arquivo de cada sensor para a forma e o tipo.
- **Testes:** `tests/test_force_tsa_run.py` (25) cobre:
  - o executor igual às chamadas uma a uma;
  - blocos pequenos iguais a um bloco só;
  - cada parâmetro sem suporte recusado pelo nome antes de escrever;
  - a retomada depois de uma falha;
  - o marcador de outro `.prm`, o tile vazio, o `STOP`, o CLI e o momento de um valor.

**29g, o aceite da parte A.**

- **O ambiente.** O env `force-ref` continua no WSL, ao contrário do que se anotou em 2026-12-17.
  Conferido em 2026-12-18:
  - `source ~/force-ref-work/env.sh` ativa o conda `force-ref` (`~/anaconda3`);
  - `~/force-bin/force-higher-level` é a 3.11.00.

  Lembrar das duas armadilhas da 23: o `OMP_NUM_THREADS` e o shim de tempo.
- **Os cinco `.prm` reais chegaram em 2026-12-19**, sem ARD: `LND_base`, `indeces_short`,
  `indeces_v2_short`, `pheno_short` e `spectemp_short` (TSA), mais o `l2ps.prm` (Level 2, parte B),
  os `.til` e os shapefiles.
  - Ficam fora do repositório, porque têm os caminhos do servidor e o usuário do colega. O script
    recebe a pasta como argumento.
  - Quatro deles são lidos e planejados sem recusa, só com o aviso das 14 chaves antigas.
  - O `indeces_short` tem `DIR_HIGHER` e `DIR_PROVENANCE` vazios no próprio arquivo, e é recusado
    por isso, como o FORCE faria.
  - As reconstruções em `tests/data/force_prm/` tinham só parte das chaves. Por exemplo, os reais
    têm `DATE_RANGE` de 2017 e `BLOCK_SIZE = 0` sem `CHUNK_SIZE`.
- **Os cinco `.prm`.** Com os caminhos trocados e um tile, rodam no `force-higher-level` sobre o
  cubo sintético do `force_tsa_cube.py` (Sentinel-2A e LND08). As mesmas `.prm` rodam no
  `zeit.force_tsa`.
- **A comparação, produto a produto:**
  - TSS com o mesmo conjunto de observações;
  - TSI, folds, POL, PCT, TRO e CAO iguais ou ±1 no int16;
  - as diferenças de propósito da 23a explicadas pixel a pixel.
- **Conferir** que `linear_trend` e `cat` leem o `(metric, year, y, x)` do `polar_metrics` com
  `dim="year"`.
- **Se der**, um tile real do Sentinel-2: ARD feita pelo `force-level2` em algumas cenas, para não
  depender só do sintético.
- **No site**, uma seção "De um `.prm` do FORCE ao Zeit" no tutorial `force_tsa.md`: cada
  parâmetro com a função e o argumento que o fazem, e a linha na página de validação.

**29g: o que foi feito (2026-12-19, sem release)**

- `benchmarks/vs_originals/force_prm_real.py` (`prepare <pasta>` e `compare`) e
  `force_prm_real.sh` (o FORCE no WSL).
  - Os `.prm` são lidos da pasta do usuário e não entram no repositório.
  - As cópias trocam só o necessário: as pastas, o tile (`FILE_TILE` e `X/Y_TILE_RANGE`), os
    threads (1/6/1) e o `RESOLUTION` (10 → 30, o pixel do cubo).
  - A comparação usa a classificação pixel a pixel do `force_tsa_run.py`.
- **Achado: o FORCE 3.11.00 recusa os cinco arquivos como estão.** Faltam 22 chaves que a 3.11
  exige ("parameter X was not set").
  - O Zeit os lê com os padrões do template e um aviso.
  - Na comparação, as 22 chaves entram nas duas cópias com os valores do `force-parameter`.
  - Duas exceções: o `CHUNK_SIZE = 0 0` do template, que o próprio FORCE recusa, vira
    `3000 3000`; o `TARGET_SENSOR` é o que o Zeit deriva de `SENSORS`.
  - O `indeces_short` tem `DIR_HIGHER` e `DIR_PROVENANCE` vazios no arquivo e é recusado pelos
    dois lados.
- **Resultado nos cubos de ruído** (SEN2A para os quatro de Sentinel-2, LND08 para o
  `LND_base`). São 8 execuções: os 5 arquivos e 3 companheiras que gravam o TSI para a
  classificação.
  - 56 arquivos, 59,1 milhões de valores, **0 sem explicação**. A estrutura é igual em todos, e o
    SEN2B sem arquivos é aceito pelos dois.
  - O `pheno_short` (POL, TRO, CAO, PCT) dá 95,97% igual e 96,49% a ±1, por causa dos 275.213
    valores do `in_ce`, mais 216 de propagação do ±1 do TSI.
  - Os outros dão 99,98-100% igual e 100% a ±1.
  - O FORCE levou de 0,45 a 5,5 s; o Zeit, de 2,7 a 9,5 s (o custo fixo do leitor, ver a 29f).
- `linear_trend` e `cat` leem o `(metric, year, y, x)` do `polar_metrics` com `dim="year"`: o TRO e
  o CAO do executor batem.
- **No site:** a seção "A project's own parameter files" na página de validação e o parágrafo
  "Files of an older FORCE" no tutorial.
- **Não feito:** o tile real de Sentinel-2 com ARD do `force-level2` ("se der"). Isso pede baixar
  cenas L1C e rodar o Level 2 do FORCE. Fica para quando houver ARD real do projeto.
- Com isso a **parte A da fase 29 está completa**. A parte B (29h-29j) só se pedida.

### Parte B: o Level 2 (só se o ARD também sair do Zeit)

**29h, a grade de datacube e o recorte em tiles.** `zeit.datacube_grid(definition)` lê ou monta a
definição (WKT, origem geográfica, tamanho do tile; o que o `force-cube-init` faz).

- `zeit.to_force_cube(scene, root, *, grid, resampling="cubic", max_cloud_tile=None)` reprojeta a
  cena (`DO_REPROJ`, `RESAMPLING = CC`, pelo `like=`), corta nos tiles que ela toca (`DO_TILE`) e
  grava `X####_Y####/<data>_LEVEL2_<SENSOR>_BOA.tif` e a `QAI.tif`.
- Também entram:
  - o `MAX_CLOUD_COVER_TILE`: tile com mais nuvem que o limite não é gravado;
  - o merge de duas cenas do mesmo sensor e dia no mesmo tile, como o FORCE faz;
  - o quicklook (`OUTPUT_OVV`), se for barato.
- Uma definição em WKT qualquer, como a alemã em EPSG:3035, não depende de nada de terceiros.
  **GLANCE7 e Equi7 ficam para depois de conferir a licença** (o motivo está na 23). Quem quiser
  GLANCE7 escreve a definição à mão. *(Conferida em 2026-12-19: ver "29h parte 1: o que foi
  feito".)*
- O `level2_series` ganha `cube=` (uma grade) como alternativa ao `like=`.
- Testes:
  - a definição igual à do `force-cube-init` para os mesmos parâmetros;
  - os tiles de uma cena iguais aos do `force-l2ps` com `DO_TILE` (posição, nomes e valores, com o
    mesmo resampling);
  - o merge do mesmo dia.

**29h parte 1: o que foi feito (2026-12-19, sem release)**

- `zeit.datacube_grid(definition=None, *, projection=, origin=, tile_size=, block_size=,
  resolution=, origin_type="geo", like=)` e `zeit.datacube_continents("GLANCE7", like=)`.
  - O retorno é o dict do `read_datacube_definition`, mais `resolution` e `block_size`.
  - Ela parte de uma definição existente (pasta, `.prj`, dict, cubo) ou de parâmetros, como o
    `force-cube-init` (WKT, EPSG ou PROJ; origem geográfica ou de mapa).
  - Valida como o FORCE: o tile é múltiplo da resolução e do bloco.
- **As licenças**, conferidas em 2026-12-19:
  - **GLANCE** (github.com/measures-glance/glance-grids): BSD-3-Clause. Portado do
    `glance7-ll.c`, com o aviso no `THIRD_PARTY_NOTICES.md`.
  - **Equi7**: o código do pacote atual é MIT, mas os dados da **V13**, que é a do `equi7-ll.c`
    do FORCE, são **CC BY-NC-SA 4.0** (`license/Equi7Grid_V13_License.pdf`). Isso é incompatível
    com a GPL, então `EQUI7*` é recusado com o motivo.
  - A V14 é CC BY 4.0, mas tem outra origem e não bateria com o FORCE. Só se for pedida.
- **GLANCE7.** `"GLANCE7-EU"` etc. dá a grade de um continente: tile de 150 km, origem no canto do
  continente, `ORIGIN_*` e `TILE_SIZE` ignorados com aviso, como o FORCE.
  - Com `"GLANCE7"` sem continente, o FORCE grava um cubo por continente que a cena toca: os
    quatro cantos mais o `tile_find` e a lista de tiles permitidos. Aqui, `datacube_continents`
    devolve a lista e `datacube_grid("GLANCE7", like=)` devolve a grade quando há só um.
- **Achado: o FORCE 3.11.00 troca os cantos de NA e OC.** O `ulx7`/`uly7` do `glance7-ll.c` tem o
  canto da Oceania na posição da América do Norte e vice-versa, comparado ao
  `GLANCE_GRID_V01_PARAMETERS.yml` do projeto. As WKT e as listas de tiles são as do projeto.
  Conferido no fonte. O Zeit segue o FORCE e avisa. A Europa (o `l2ps.prm` do projeto) não é
  afetada. Vale relatar ao FORCE.
- **Testes** (`tests/test_datacube_grid.py`): os `.prj` que o `force-cube-init` escreveu estão em
  `tests/data/datacube_grid/` e ficam iguais. São EPSG:3035 do cubo alemão, UTM 32, uma string
  PROJ com tile retangular, a WKT ESRI e os sete continentes do GLANCE7.
- **Bug do FORCE:** o `force-cube-init` não aceita `-m`, porque falta o `m` no getopt. A origem de
  mapa foi testada por ida e volta.

**29h parte 2: o que foi feito (2026-12-19, sem release)**

- `zeit.to_force_cube(scene, root, *, grid, resampling="cubic", max_cloud_tile=None,
  resolution=None, tiles=None, sensor=None, date=None, merge=True)` faz o mesmo que o
  `force-l2ps` com `DO_REPROJ` e `DO_TILE`.
  - Entradas: o `Dataset` do `level2`, a pasta dele ou um BOA do FORCE sem reprojeção.
  - Saídas: os tiles `X####_Y####/<data>_LEVEL2_<SENSOR>_BOA|QAI.tif`, com as opções e os
    metadados do FORCE, e o `datacube-definition.prj`.
  - `"GLANCE7"` escreve um cubo por continente que a cena toca.
  - `MAX_CLOUD_COVER_TILE` é aplicado.
  - Merge do mesmo dia: o BOA é a média truncada; o QAI segue o `merge_qai_from_values`.
- `level2_series(cube=, cube_tile=, cube_resolution=)` e o mesmo no `load_level2_series`, como
  alternativa a `like=`.
- **O que foi preciso para bater com o FORCE.** O FORCE passa a fonte inteira como janela ao
  warper. Por isso a escala do kernel (`dfXScale`) é a razão dos tamanhos, não a que o `gdalwarp`
  calcula.
  - O `to_grid` ganhou `kernel_scales=`. Sem esse parâmetro, nada muda.
  - Sem isso, `gdalwarp` e `load_raster(like=)` diferem do FORCE em 90 a 98 % dos pixels.
- **Comparação** (`benchmarks/vs_originals/force_cube.py`): foi numa granule S2 **sintética** de
  10980², porque não havia L1C real no disco e nada foi baixado.
  - A entrada do Zeit é o Level 2 do próprio FORCE sem reprojeção, então só o passo do datacube é
    comparado.
  - Ficaram idênticos: a lista de tiles, os nomes, o `.prj`, a estrutura e os metadados.
  - O BOA é igual em 99,76 a 99,99 % (CC, BL), com a diferença em ±1. No NN, 2641 de 198 M
    valores diferem. O QAI difere em poucos valores por tile.
  - Toda a diferença vem do PROJ (9.8.1 no Zeit, 9.6.2 no FORCE): 0,3 mm em y.
  - Prova: o Catmull-Rom calculado à mão nas coordenadas do PROJ do FORCE reproduz o FORCE em
    160 000 de 160 000 pixels.
- **Ficou em aberto:**
  - OVV, DST, VZN, HOT, AOD, WVP e a proveniência.
  - O tempo é 590 s no Zeit contra 222 s no FORCE (GLANCE7, 4 tiles, 8 threads).
- **A aceitação real (2026-12-19).** Foram duas granules S2A de Berlim, T33UUU e T33UVU de
  2023-06-05, mesma órbita, em GLANCE7 com CC e `MAXTC 75`. Os scripts estão em
  `benchmarks/vs_originals/force_cube_real.py`.
  - Ficaram idênticos os 4 tiles, os nomes, o `.prj` e os metadados.
  - Nos pixels da 1ª cena, o BOA é igual em 99,7 %, com a diferença em ±1 (o PROJ).
  - **A regra do merge é exata.** Os tiles de duas cenas do FORCE são iguais à combinação dos
    tiles do FORCE de cada cena sozinha: 0 de 1,08 bilhão de valores diferem.
  - Na 2ª cena, 94 a 97 % dos valores são iguais. A causa é do próprio FORCE: com `DO_REPROJ`
    ou `DO_TILE`, ele recorta a cena à grade de ângulos antes da correção (`meta-ll.c` ~1107).
    Isso muda a cobertura e as dark targets do AOD, então o plano do FORCE não é a entrada exata
    do cubo do FORCE em cenas com borda sem dados.
  - Imitar esse recorte no `level2` do Zeit seria outra tarefa, só se pedida.
  - Tempo: o Zeit levou 243 e 498 s, e o FORCE com cubo 201 e 245 s.
- A lista de tiles permitidos do GLANCE7 **não** é usada pelo `tile_level2`, conforme o fonte.
  Só os módulos de nível superior a usam. O Zeit segue o fonte.

**29i: o que foi feito (2026-12-19, sem release)**

- `zeit.level2(..., cloud_buffer=300.0, shadow_buffer=0.0, snow_buffer=0.0)` em metros, como o
  `CLOUD_BUFFER`, `SHADOW_BUFFER` e `SNOW_BUFFER` do FORCE (`finalize_cloud` e `potential_cloud`
  do `cloud-ll.c`).
  - Raio `int(buffer/10)` truncado, círculo do ponto médio do `buffer_`.
  - A sombra e a neve dilatadas marcam o bit em todo pixel observado, também sob nuvem, como o
    FORCE faz.
  - `0` desliga. Os padrões reproduzem a saída de antes bit a bit.
  - O FORCE do exemplo usa 90 e 30. *(2026-12-19: o usuário decidiu trocar. Os padrões agora são
    300/90/30, e `shadow_buffer=0, snow_buffer=0` dá o QAI de antes. O digest do
    `level2_series` recusa uma pasta antiga com os novos padrões e a aceita com 0/0.)*
  - `level2_series(level2_kw=)` repassa os buffers, e o digest do marker inclui os novos.
- **Contra o FORCE** (`benchmarks/vs_originals/level2_buffers.py`, mesma granule sintética da
  29h): a dilatação do Zeit sobre as máscaras do próprio FORCE (rodada 300/0/0) reproduz as
  rodadas 300/90/30 e 150/45/60 com 0 pixels diferentes no anel de nuvem, na sombra, na neve e no
  bit off.
- **`CLOUD_THRESHOLD`** só age no teste de probabilidade do Landsat (`cloud-ll.c:1778`). No S2 o
  FORCE usa o teste de paralaxe. **`SHADOW_THRESHOLD`** é do `shadow_matching` do FORCE. O Fmask
  4.7 do Zeit não tem equivalente para nenhum dos dois, então nenhum foi exposto, e isso está na
  doc.
- **Cirrus:** o FORCE marca cirrus (estado 3) pela B10 e tem `CIRRUS_BUFFER`; o Fmask do Zeit
  nunca marca cirrus. O comentário antigo "as in FORCE" estava errado e foi corrigido.
  `cirrus_buffer` não foi criado, porque sem detecção não teria efeito. Portar a detecção de
  cirrus do FORCE muda o QAI padrão: fica como ideia, só se pedida.

**29i, os parâmetros de máscara do `level2`.** Hoje o buffer de nuvem fica fixo em 300 m (o valor
destes `.prm`) e o Fmask do Zeit usa os parâmetros do S2.

- Expor `cloud_buffer`, `shadow_buffer` e `snow_buffer` em metros (`CLOUD_BUFFER`,
  `SHADOW_BUFFER`, `SNOW_BUFFER`; aqui 300, 90 e 30) e `cirrus_buffer`. A dilatação é a mesma
  do core que a 28c escreve para os construtores do STAC.
- Ver no `cloud-ll.c` o que `CLOUD_THRESHOLD = 0.225` e `SHADOW_THRESHOLD = 0.02` controlam, e se
  o Fmask 4.7 do Zeit tem o parâmetro equivalente. Se não tiver, documentar a diferença em vez de
  inventar.
- O `MAX_CLOUD_COVER_FRAME` já é o `max_cloud` do `find_l1c`.
- Testes: cada buffer em máscaras feitas à mão e o padrão sem mudança nenhuma.

**29j, o Level 2 do Landsat (L1 → BOA).** O item "Landsat" da 23g e do "Depois" da 25. É a etapa
grande. O que já existe ajuda: o `l2.rs` já tem os ramos do Landsat no vapor d'água (da LUT ou de
uma constante). O que falta:

- o leitor do L1 do Collection 2: `MTL.txt`, a conversão de DN para TOA e para temperatura de
  brilho, e o `TIER`. Com 1, só L1TP/T1; com 2, também T2; com 3, também RT;
- os ângulos: o sol pelo `solpos.rs`, a visada como o FORCE a faz no Landsat. As bandas
  SZA/VZA do C2 são uma opção a comparar;
- o ramo Landsat do Fmask 4.7, que a porta atual deixou de fora: a temperatura, as
  probabilidades de temperatura, o teste de nuvem fria e os parâmetros dos sensores
  L4-L9 (`FmaskParameters.m`);
- o `IMPULSE_NOISE`, que só vale para o TM e o ETM+ de 8 bits;
- o vapor d'água: conferir no fonte o que o FORCE faz com `DIR_WVPLUT = NULL` e
  `WATER_VAPOR = NULL` no Landsat, que é o caso destes `.prm`;
- o BRDF pelo `nbar` (23c) e o resto da correção pelo core que já existe.

O acesso é o obstáculo de sempre: o L1 do Landsat C2 pede login no USGS, e o Planetary Computer só
tem o MSS. O `find_l1c`/`download_l1c` do Landsat depende disso; decidir a fonte antes de começar.

*(2026-12-19: o usuário pediu outra fonte, que não o login do USGS.)* Fontes conferidas:

- O STAC do LandsatLook (`landsatlook.usgs.gov/stac-server`, coleção `landsat-c2l1`) é aberto
  para busca.
  - Os arquivos (`landsatlook.usgs.gov/data/...`) redirecionam para o login do ERS do USGS;
    testado em 2026-12-19.
- O bucket público do Google (`gcp-public-data-landsat`) tem só a Collection 1. A Collection 2
  está num bucket *requester pays* do Google.
- O AWS `usgs-landsat` também é *requester pays*: pede uma conta AWS e o download é cobrado de quem
  baixa.
- O Earth Engine tem o L1 do C2 (`LANDSAT/LC08/C02/T1`...), com conta do GEE.
- O Copernicus Data Space tem produtos Landsat processados pela ESA, com conta do Copernicus. O
  formato e a coleção ainda não foram conferidos.

Falta o usuário escolher entre essas.

*(2026-12-19, decisão:* "qualquer uma que não precise ser manual".*)* Todas pedem uma conta criada
uma vez. Depois disso, a escolhida é o **AWS `usgs-landsat`** (*requester pays*), sem nenhum passo
manual:

- A busca pelo STAC do LandsatLook é aberta e devolve os `s3://usgs-landsat/...` de cada banda.
- A leitura e o download podem ir pelo GDAL (`/vsis3/`, `AWS_REQUEST_PAYER=requester`) com as
  credenciais do usuário, sem `boto3`.
- São os mesmos arquivos do USGS (COG, `MTL.txt`, `ANG.txt`), que o `force-l2ps` lê como estão. O
  Earth Engine não entrega o `MTL`, e o Landsat do Copernicus é processado pela ESA.
- O custo é de centavos por cena. O Zeit não deve baixar nada sem `requester_pays=True` explícito.
- Faltam as credenciais da AWS: não há `~/.aws` nesta máquina. Sem elas, a 29j avança até o
  aceite com dados sintéticos e para antes da comparação com o `force-l2ps`.

O aceite é contra o `force-l2ps` nas mesmas cenas (L8 e L9; L5 e L7 depois), produto a produto, e
contra o L2 do USGS como referência independente, como na 23g.

**29j parte 1: o que foi feito (2026-12-19, sem release).** O código entrou no `main` dentro do commit
99e16ce, cuja mensagem é da 28c/28d: outro agente fez commit do índice compartilhado.

- `zeit.find_landsat_l1(wrs=, bbox=, start=, end=, sensors=, tier=1, max_cloud=)`: busca no
  STAC aberto do LandsatLook e devolve os `s3://usgs-landsat/...` e o SHA-512 de cada arquivo.
- `zeit.download_landsat_l1(..., requester_pays=False)`: sem `requester_pays=True`, dá erro.
  - Assina as requisições com AWS SigV4 (sem `boto3`), com as credenciais do ambiente ou de
    `~/.aws/credentials`.
  - Baixa o `MTL.txt` e as bandas que o FORCE lê, com `.part`, tamanho e SHA-512 conferidos.
- `zeit.read_landsat_l1(folder)` faz o mesmo que o FORCE (`meta-ll.c:267` e `convert_level1` do
  `read-ll.c`):
  - o parse do `MTL.txt`, as bandas na ordem do FORCE e o tier pelo MTL;
  - a TOA `(radd + rmul·DN)/cos(zen)·10000` truncada para int16;
  - a BT pelo `lmax/lmin/qmax/qmin` e K1/K2, ×100.
- Diferença ainda aberta: o FORCE usa o sol por célula (`sunpos`), e aqui o padrão é o
  `SUN_ELEVATION` da cena (`cos_zenith=` aceita um array). Isso fica para a montagem do `level2`
  do Landsat.
- Testes: `tests/test_landsat_l1.py` (31 testes e 1 de rede, com `ZEIT_TEST_NETWORK=1`).
  - A busca real no STAC funciona.
  - O download e a assinatura foram testados só com mocks, porque faltam credenciais da AWS.
  - O MTL usado é sintético.
- Próximas partes:
  - o ramo Landsat do Fmask (temperatura, nuvem fria, parâmetros L4-L9);
  - a montagem do `level2` do Landsat (sol por célula, visada `viewgeo`, vapor d'água sem LUT,
    BRDF);
  - o `IMPULSE_NOISE` e o `BUFFER_NODATA`;
  - a aceitação contra o `force-l2ps`, que precisa das credenciais.

**29j parte 2: o que foi feito (2026-12-19, sem release).** O ramo Landsat do Fmask 4.7 no core
(`rust/zeit-core/src/fmask/`), para TM, ETM+ e OLI/TIRS:

- `FmaskParameters::for_sensor` (enum `Sensor`), com os valores do `.m`: OLI 0,3/17,5/90 m,
  TM e ETM+ 0/10/150 m. O padrão continua o do S2.
- A BT entra em `DetectSnow` (`bt < 1000`), `DetectPotentialPixels` (`bt < 2700`; sem a banda
  de cirrus no TM/ETM+, não há o teste), `DetectPotentialCloud` (`probwTemperature`,
  `NormalizeBT` com a regra de distância do `stratiedSampleHanlder`, `problTemperature`, o teste
  de nuvem fria) e `DetectPotentialFalsePositivePixels` (`graythresh` da BT).
  - Ficam no novo `thermal.rs` e em `quantile`/`graythresh_otsu` do `mlab.rs`.
- A sombra usa a geometria do Landsat (`getSensorViewGeo`, `getRealCloudPosition`) e a altura
  pela temperatura (`Tsimilar 0,3`, `Tbuffer 0,95`).
- O ramo do S2 não mudou: as funções antigas chamam as novas sem BT. Os 42 testes antigos
  passam sem mudança. As comparações do S2 com o Octave (`fmask4.py` e `fmask4_shadow.py`)
  foram rodadas de novo, sem diferença.
- Binding: `fmask_run.run_fmask(..., sensor=, bt=)` e o submódulo `_core.fmask_landsat`, usado só
  no benchmark. Ainda não há API pública: ela vem com a montagem do `level2` do Landsat.
- Comparação com os `.m` originais no Octave (`benchmarks/vs_originals/fmask4_landsat.py`):
  - 7 cenas sintéticas, 10 casos: L8, L7 e L5, com e sem DEM, nuvens quentes e frias, neve,
    água, saturação;
  - 278 comparações e 25,97 milhões de valores, 0 diferenças;
  - o `NormalizeBT` com DEM difere em ~1e-12 centésimo de grau, porque o `regress` usa QR e o
    Rust usa a forma fechada;
  - o Octave levou 81 min (o `rangesearch`). O Rust roda cada cena em menos de 0,4 s.
- Ressalvas (em `docs/benchmarks/vs-originals.md`):
  - o `graythresh` de referência é um shim escrito da documentação do MATLAB, porque o do Octave
    trata o vetor como histograma;
  - o sorteio é o mesmo gerador nos dois lados, não o `rng(1)` do MATLAB;
  - a entrada é a do FORCE, arredondada para int16, enquanto o `nd2toarbt.m` usa float32. O
    efeito disso não foi medido.
- Comparação com o FORCE: ainda não. O FORCE usa o seu próprio `cloud-ll.c`, que não é o Fmask
  4.7, então a comparação com o `force-l2ps` entra na parte 4, sobre o produto inteiro.
- Testes: `cargo test fmask` com 47 testes e `tests/test_fmask_landsat_core.py` com 8; mais os
  testes de fmask/level2 do pytest, 145 no total.
- Próximo: a parte 3, a montagem do `level2` do Landsat.

**29j parte 3: o plano (2026-12-19, pausada a pedido do usuário antes de começar o código).** O
core já tem o Landsat na correção atmosférica: o `Mission::Landsat` no `sunview.rs` (sol por
célula, `viewgeo`, `view_angle`), as RSR do LND04-09 no `radtran_tables.rs` e o vapor d'água pela
LUT no `l2.rs`. A entrada da cena é que só aceita o Sentinel-2:
`l2scene::level2_scene` recebe o `L1c` do `s2l1c` (13 bandas, `Mission::Sentinel2` fixo, os
`bounds_level1`/`convert_level1` do S2), e o `zeit.level2` lê o `.SAFE`. Três tarefas, nesta ordem:

- **3a (core):** um `landsat_l1.rs`, no molde do `s2l1c.rs`, com o ramo Landsat do FORCE:
  - o `MTL.txt` no `Meta`/`Cal` (`meta-ll.c`, a partir da linha 267; a detecção de missão e
    resolução por volta da linha 1459; saturação 255/65535 pelo `dtype`, linhas 316-326);
  - o `bounds_level1`;
  - o `convert_level1` (`read-ll.c`), com a TOA e a BT. Conferir no C qual zênite solar ele usa,
    o da célula ou o da cena;
  - o `impulse_noise_level1` (`read-ll.c`, linha 245; só `dtype` 8, gated por `IMPULSE_NOISE`);
  - aceite contra o `force-l2ps` numa cena Landsat sintética (MTL e GeoTIFFs com os nomes do
    USGS, uma OLI e uma TM/ETM+). Com `DO_ATMO = FALSE` o FORCE gera a TOA, sem download nenhum.
    Comparar TOA, BT e os bits de sem-dado e saturação.
- **3b:** um `level2_scene` genérico pelo sensor (missão, número de bandas, os domínios das
  bandas no `brdf_fn`), com o S2 bit a bit igual, mais o binding.
- **3c:** o `zeit.level2` com uma pasta Landsat:
  - lê com o `read_landsat_l1`;
  - roda o Fmask com `sensor=` e `bt=`, a 30 m, com cirrus só no OLI;
  - pula o `_toa_merge`/`_toa_coregister` e os ângulos do `MTD_TL.xml`;
  - usa as bandas BOA do Landsat (conferir no `table-ll.c`) e os nomes de sensor `LND0x`;
  - passa o `DIR_WVPLUT` (o padrão do FORCE com `NULL` no Landsat ainda não foi conferido,
    `atmo-ll.c` por volta das linhas 2059-2062).
- Depois a parte 4, o aceite em cena real contra o `force-l2ps`, que precisa das credenciais da
  AWS do usuário.

**29j parte 3a: o que foi feito (2026-12-20, sem release).** O ramo Landsat do Level 1 do FORCE
no core, em `rust/zeit-core/src/landsat_l1.rs`:

- `parse_metadata` lê o `MTL.txt` como o `parse_metadata_landsat` (`meta-ll.c`):
  - `fgets` de 1024 bytes e `strtok_r` em ` =":`, com cada par vizinho de palavras lido como
    (tag, valor);
  - a regra "só grava se ainda é fill", então vale o primeiro valor de uma tag repetida;
  - no Collection 2, os `FILE_NAME_BAND_*` que vêm antes do `SPACECRAFT_ID` não contam;
  - o sufixo `_VCID_1` do ETM+, os K1/K2 padrão do L4, L5 e L7, o tier e o `check_metadata`. O
    quirk do C é mantido: ele testa o `lmax` duas vezes e nunca o `lmin`.
- O `meta::Cal` ganhou `lmax`, `lmin`, `qmax`, `qmin`, `rmul`, `k1`, `k2` e `fill`. O S2 não muda.
- O `bounds_level1` e o `impulse_noise_level1` reproduzem os quirks do C:
  - a ordem dos `break` e o `tvalid` (o erro de térmica zerada);
  - o QAI muda durante a varredura;
  - o segundo maior desvio padrão só é atualizado por um novo máximo.
- O `convert_level1` faz a TOA e a BT com os tipos do C. O zênite é o `cZEN` da célula grossa do
  `xy_sun`, ou seja, o sol por célula, não o da cena. Uma reflectância menor que `FLT_MIN` vira
  sem-dado e marca o pixel como off; na banda cirrus vira 0. O ramo antigo pelo E0 está portado,
  mas o `check_metadata` do C o torna inalcançável.
- O binding é `zeit._core.landsat_l1.run`. A API pública vem na 3c.
- Comparação com as funções C do FORCE (`benchmarks/vs_originals/force_l1_landsat.py`):
  - o harness `force_l1/main_landsat.c`, ligado aos objetos do `force-l2ps`, roda o
    `parse_metadata` real, o `bounds_level1`, o `sun_target_view` e o `convert_level1`, este
    com o `cZEN` do próprio C;
  - 15 cenas sintéticas: C2 L4, L5, L7, L8 e L9; C1 L5 e L7; tiers; sol baixo; térmica zerada;
    12 aceitas × 4 rodadas (buffer e impulse ligados e desligados);
  - 106.168.726 valores, 0 diferenças: metadados, QAI depois do bounds, QAI final sem o bit de
    sol baixo, TOA e BT, e as 6 recusas.
- Testes: `cargo test landsat_l1` (14) e `tests/test_landsat_l1_core.py` (8).
- **Bugs do C corrigidos, não reproduzidos** (decisão do usuário em 2026-12-20: "se for um bug
  podemos arrumar sim e não reproduzir o erro"). Não há chave de compatibilidade.
  1. O `check_metadata` testa o `lmax` duas vezes e nunca o `lmin`: o Zeit testa o `lmin`.
  2. Uma cena C2 T1 ficava com o tier -32768, porque o C2 não tem `DATA_TYPE`. Agora a
     `COLLECTION_CATEGORY` dá T1 = 1, T2 = 2, RT = 3, e vence o `DATA_TYPE`.
  3. No `impulse_noise_level1`, o "segundo maior" desvio padrão só mudava com um novo máximo.
     Agora é o segundo maior de verdade.
  4. Uma reflectância ×10000 acima do `short` dava a volta pela conversão do gcc. Agora fica em
     32767, como o FORCE já faz na temperatura.
- Ficam como no C, por não serem bugs:
  - vale o primeiro valor de uma tag repetida;
  - a primeira lista de nomes do C2 é ignorada;
  - o QAI muda durante a varredura do ruído de impulso;
  - reflectância negativa vira off, e na cirrus vira 0;
  - o ramo pela E0 é inalcançável.
- O `force_l1_landsat.py` explica cada diferença pela sua classe e falha em qualquer outra.
  Ganhou uma cena sem `RADIANCE_MINIMUM`. Total de 106.168.727 valores:
  - 119.989 diferenças esperadas, das quais 11.460 são pixels do ruído de impulso, refeitos em
    Python com as duas regras e 0 erros, e 45.342 são valores presos em 32767;
  - 0 diferenças sem explicação.
- **O mesmo estouro no Sentinel-2 e no `l2.rs` — Feito (2026-12-26, a pedido do usuário):** fora da faixa o valor satura (`l2::short`).
  - Só três lugares estouravam: o TOA do Sentinel-2 e, na correção de adjacência (também do Landsat), o `rf` e o `bck`, já com TOA de ~2.
  - Um pixel saturado (DN 65535) tinha TOA -1001. Injetado na cena real de 2023, a BOA do azul ia a -0,24; agora fica em 3,2767.
  - `force_l1.py`: 295.724.368 valores, 18.847.085 diferenças esperadas (todas no TOA), 0 sem explicação.
  - `force_l2.py`: com a chave interna `wrap_short`, 141.954.686 valores iguais ao FORCE em 14 cenas. Sem ela (o padrão), só difere a 14ª,
    feita para estourar: 92.825 valores.
  - A cena real de 2023, onde nada estoura (DN máximo 17.949): 21 saídas, 2,65 bilhões de valores, 0 diferentes antes e depois. Por isso o
    `force_l2ps_real.py` não foi rodado de novo.
- Próximo: a 3b, o `level2_scene` genérico pelo sensor.

**29j parte 3b: o que foi feito (2026-12-22, na 3.15.0).** O `level2_scene` aceita Sentinel-2 ou Landsat:

- No core (`l2scene.rs`), o enum `SceneL1` e o `LandsatScene`, que leva o que só o Landsat precisa:
  o impulse, a fonte do vapor d'água e o `to_geo`. O `landsat_toa` devolve o QAI e a TOA antes da
  topografia, que é o que o Fmask vai receber.
- O `to_geo` existe porque o `viewgeo` do Landsat pede a lon/lat do meio do topo e da base da faixa.
  Esses pontos não são cantos da grade grossa: a `GeoTable` devolveria NaN em silêncio. Sem
  resposta, a cena agora dá erro.
- Binding: `describe_landsat`, `prepare_landsat` e `run_landsat` no `_core.l2scene`. As funções do
  S2 não mudaram.
- S2: 112 saídas em 4 configurações de uma cena sintética (1200 x 1080), iguais byte a byte antes e
  depois. Nessa cena não há alvos de AOD. A cena real 23LKC não foi refeita: os dados não estão
  mais no disco.
- Contra o `force-l2ps` real (`benchmarks/vs_originals/force_l2ps_landsat.py`), em cenas sintéticas
  de L8, L9, L7 e L5, com e sem BRDF: com as flags, o sol, a geografia e o fator BRDF do FORCE,
  956.802.688 valores, 0 diferenças. É a primeira vez que as bandas TEMP e CIRRUS passam pela
  correção na comparação.
- Com o sol, o BRDF e a projeção do Zeit, a média fica entre 0,04 e 2,1 (×10000). Os máximos (até
  27.856) estão na iluminação rasante; com cosseno de incidência >= 0,2, o maior é 477.
- `WATER_VAPOR = NULL` no FORCE vale 0 cm: não corrige o vapor. Uma LUT ou outra constante ainda
  não foi comparada na cadeia inteira. A 3c precisa decidir o padrão do Zeit.
- Próximo: a 3c, o `zeit.level2` com uma pasta Landsat.

**29j parte 3c: o que foi feito (2026-12-22, na 3.15.0).** O `zeit.level2` aceita a pasta de um Landsat Level 1:

- `zeit/_level2_landsat.py`: a grade e o CRS vêm dos arquivos das bandas, conferidos com o MTL. O USGS distribui
  o hemisfério sul na zona UTM norte (326xx), com `y` negativo; o `read_landsat_l1` dava 327xx, corrigido.
- O Fmask 4.7 roda a 30 m com a temperatura de brilho (a cirrus só no OLI) e o sol do MTL.
- `water_vapor` é obrigatório no Landsat (cm ou a pasta das tabelas `WVP_*.txt`). O 0 do FORCE só quando dado.
  `max_tier` e `impulse_noise` são só do Landsat. Na CLI, `--water-vapor`. A série segue só Sentinel-2 e recusa os três.
- Defeito achado na revisão, que valia também para o Sentinel-2: com um DEM sem relevo, a regressão da correção
  topográfica do passo da sombra (`DetectPotentialCloudShadow.m`) não tem solução e o Fmask quase não achava sombra.
  Agora as bandas não são corrigidas nesse caso; `fmask_compat=True` mantém o cálculo antigo.
- Cenas sintéticas de 2300 x 2000, com a sombra no lugar que o sol do MTL dá. Recall da sombra em terra com DEM plano:
  L8 de 0,000 para 0,993, L5 de 0,012 para 0,997. Com relevo, L8 0,994, igual antes e depois. A precisão fica entre
  0,72 e 0,78 em terra; o Fmask alarga a sombra em 3 pixels.
- Falta: uma cena real, e o tempo e a memória de uma cena inteira (cerca de 7700 x 7700).
- Próximo: a parte 4, a cena real contra o `force-l2ps`. Precisa das credenciais da AWS do usuário.

**29k, a detecção de cirrus do FORCE no `level2`** (pedida pelo usuário em 2026-12-19 para
registro; feita em 2026-12-22, ver abaixo). Na época, o Fmask do Zeit nunca marcava cirrus (estado 3 do QAI). O
FORCE marca, e na granule sintética da 29h foram 5,98 milhões de pixels.

- No FORCE:
  - a detecção vem do `cloud-ll.c` (~104-117): o TOA da B10 contra o limiar `70 + 70·z²`
    (conferir no fonte o que é `z` e a escala);
  - o `CIRRUS_BUFFER` (`param-ll.c:84`, padrão 0) e as prioridades do `finalize_cloud`
    (~145-158): cirrus só onde não há nuvem dilatada.
- No Zeit:
  - `cirrus=` no `level2`, mais `cirrus_buffer=` em metros, como os outros buffers da 29i;
  - no core, no `to_qai_buffers` (`fmask/run.rs`).
- **Muda o QAI padrão**, como a troca dos padrões da 29i: decidir o padrão, provavelmente o do
  FORCE, ligado. Isso deve ser dito na página da versão, junto com a forma de obter o resultado
  antigo. O marker do `level2_series` também tem de separar as pastas antigas.
- Aceite:
  - contra o `force-l2ps` com as flags do próprio FORCE, como na 29i: o estado 3 pixel a pixel na
    granule sintética e numa cena real;
  - o efeito no acordo da máscara com o FORCE (hoje 98,1 % na 23LKC).
- O Landsat (29j) tem a B9, e o mesmo código serve aos dois.

**29k: o que foi feito (2026-12-22, na 3.15.0).** `zeit.level2(..., cirrus=True, cirrus_buffer=0.0)`, no core (`cirrus.rs`), para
Sentinel-2 e Landsat 8/9:

- **O `cloud-ll.c` não foi aberto** (decisão de licença de 2026-11-09). A regra saiu das saídas do `force-l2ps`:
  - TOA da cirrus acima de 100 e de `70 + 70·z²`, com `z` em km no centro da classe de altitude (255 classes);
  - fora da neve, já com o buffer dela. Essa exclusão vem antes do `CIRRUS_BUFFER`, que pode crescer sobre a neve;
  - o buffer dilata toda a detecção, também a que está sob nuvem. A nuvem e o anel vencem o cirrus.
- Contra o FORCE (`benchmarks/vs_originals/level2_cirrus.py`): 259.520.800 pixels em 6 rodadas sintéticas, 0 diferenças.
- **O padrão mudou:** ligado, como no FORCE. Mudam o QAI, o `dst`, os alvos escuros do AOD e as máscaras do `level2_series`.
  `cirrus=False` (CLI: `--no-cirrus`) dá o resultado de antes e reaproveita uma pasta antiga da série. Está na página de migração.
- Só roda com o Fmask do Zeit. Sem DEM o limiar é 1 % em toda parte e marca terreno alto e seco.
- **Cena real (2026-12-22), `benchmarks/vs_originals/level2_cirrus_real.py`:** 23LKC de 2023-07-28, 120.560.400 pixels, 553 a 1253 m:
  - com as flags do FORCE, 0 diferenças: os mesmos 21.231 pixels de cirrus nos dois;
  - com o Fmask do Zeit, o acordo em nuvem ou sombra fica em 98,12 % sem cirrus e 98,13 % com ele (IoU 0,911 nos dois);
  - só o estado 3, com o Fmask do Zeit: IoU 0,360. A regra é a mesma, então a diferença vem das máscaras de nuvem e neve;
  - limite: o cirrus visível é só 0,018 % da cena. Uma cena com muito cirrus, ou terreno alto, não foi testada.

### Ordem e tamanho

- **Parte A**, nesta ordem:
  - 29a e 29b, independentes entre si; a 29a é a que muda os números;
  - 29c, que depende das duas;
  - 29d, que é independente;
  - 29e, depois 29f, depois 29g.

  Com a 29a, a 29c e o PCT, os cinco `.prm` já rodam como chamadas do Zeit. A 29e e a 29f são
  comodidade e escala.
- **Parte B** só se pedida: a 29h e a 29i são médias. A 29j é a maior da fase: o leitor, o ramo
  do Fmask e o aceite. Ela depende da fonte de L1.

### Riscos

- **O filtro na banda azul do int16.** Um cubo float já escalado, ou um cubo vindo do
  `level2_series` (float × 10000), tem de passar pela mesma truncagem para reproduzir o FORCE.
  O leitor entrega o valor como o FORCE o lê.
- **Datas repetidas** (SEN2A e SEN2B no mesmo dia) nas funções do TSA: conferir antes de começar
  a 29c.
- **Memória do executor** num tile de 30 km a 10 m: tem de ir por blocos desde o início, não como
  otimização depois.
- **A licença das grades GLANCE e Equi7**, que segura o `PROJECTION = GLANCE7` do `l2ps`.
- **A versão do FORCE.** Os resultados que o projeto já tem saíram de um FORCE anterior à 3.11 (ver
  as chaves antigas na 29f). A igualdade da 29g é contra a 3.11.00. Se for preciso bater com os
  produtos antigos, primeiro descobrir a versão usada e o que mudou desde então na RBF, no filtro
  de ruído e no POL.

## Fase 30: Sentinel-2 e HLS no download do GEE, com o Cloud Score+ e a máscara alinhada (pedido de 2026-12-17) — **Feito**

O `zeit.gee` baixa compostos anuais (medoide), a série densa (para o CCDC) e as STM calculadas
no servidor, mas **só do Landsat**. A pergunta foi se dá para ter o mesmo com o Sentinel-2.

O GEE traz duas vantagens sobre o caminho do STAC:

- as STM são reduzidas no servidor, e só o resultado é baixado;
- há o **Cloud Score+**, uma máscara de nuvem para o Sentinel-2 bem melhor que o SCL do Sen2Cor,
  que não existe no Planetary Computer nem no Earth Search.

Nada é implementado agora: a fase fica registrada.

### Onde o Landsat está fixo hoje

- `harmonization.get_harmonized_collection`: L5, L7, L8 e L9 C2 T1 L2, com as bandas do TM e do
  ETM+ renomeadas para `SR_B2…SR_B7`.
- `harmonization.apply_cloud_mask`: o `QA_PIXEL`, **só os bits 3 (nuvem) e 4 (sombra)**.
- `main._compute_indices`: o `_GEE_BANDS` fixo em `SR_B*` e a escala do C2 (`× 2,75e-5 − 0,2`).
- `main.download_gee_timeseries` e `download_gee_timeseries_drive`: a coleção acima e os nomes
  `landsat_medoid_<ano>.tif`, `landsat_stm_<ano>.tif` e `landsat_dense_stack.tif`.
- `roi.resolve_roi`: aceita um tile WRS-2 (`'217/076'`), com a pegada tirada de uma cena C2.

O medoide (`composites.create_annual_medoid`), as STM (`compute_stm`) e o download em blocos ou
pelo Drive (`downloader`) não dependem do sensor.

### 30a, a máscara do Landsat igual nos dois caminhos

- **O problema.** No GEE o Landsat é mascarado só pelos bits 3 e 4 do `QA_PIXEL`. Os construtores
  do STAC (`zeit/cube.py:122`) tiram também o fill (0), a nuvem dilatada (1) e o cirro (2). A
  mesma área e o mesmo período dão séries diferentes nos dois caminhos.
  - A nuvem dilatada é o buffer do próprio USGS, e é ela que segura as bordas de nuvem.
  - O cirro só existe no L8 e no L9.
- **Proposta.** O `apply_cloud_mask` do GEE passa a usar os mesmos bits do STAC. O `mask=` da 28a
  já existe no GEE (3.12.0) e um conjunto explícito já usa esses bits; falta tornar
  `("cloud", "shadow", "cirrus")` o padrão quando `mask=None`.
  - Como muda o resultado de quem já usa, sai com nota na documentação e na versão.
  - `mask="legacy"` reproduz os bits 3 e 4 de hoje, por uma versão, para quem precisar comparar.
  - **Feito na 3.13.0 pela Fase 31**, sem `mask="legacy"`: o padrão do GEE passou a ser o mesmo do STAC (agora nuvem, sombra, cirro e neve).
- **Testes.** O `FakeEE` de `tests/test_gee_harmonization.py` registra o `bitwiseAnd` com a
  máscara 0x1F (bits 0 a 4) e a igualdade com a regra `landsat_c2` do `qa_mask`, em códigos
  feitos à mão.

### 30b, o Sentinel-2 (`sensor="sentinel2"`) — **Feito**

Implementado em `zeit.gee.harmonization`, `zeit.gee.roi`, `zeit.gee.main` e `zeit._tiles._sources` (`COPERNICUS/S2_SR_HARMONIZED`, escala `1e-4` / offset `0.0`, bandas renomeadas para `blue..swir2`, `nir="B8A"` padrão ou `"B8"`, `NDFI` recusado, deduplicação por data UTC + órbita no `dense`, validação cruzada WRS-2/MGRS em `resolve_roi(..., sensor=)` e `check_roi_for_sensor`, `scale=10` com aviso acima de 1 GB, arquivos `sentinel2_*` e `sentinel2_dates.csv` preservando os nomes do Landsat). Testes offline em `tests/test_gee_sentinel2.py`.

- **A API.** `sensor="landsat" | "sentinel2" | "hls"` em `download_gee_timeseries` e
  `download_gee_timeseries_drive`. O padrão `"landsat"` não muda nada para quem já usa.
- **A coleção.** `COPERNICUS/S2_SR_HARMONIZED` (L2A). A versão "harmonized" do GEE já tira o
  deslocamento de +1000 do baseline 04.00 (de 2022), então a escala é `× 1e-4` em toda a série.
  Conferir no catálogo antes de escrever.
- **As bandas por papel.**
  - blue B2, green B3, red B4, swir1 B11, swir2 B12;
  - nir: **B8A por padrão**, o NIR do FORCE e o que o Tasseled Cap de Crist pede no Sentinel-2
    (como no `compute_indices(band_map={"nir": "nir08"})`). `nir="B8"` dá o NIR largo a 10 m,
    para quem quiser a resolução.
  - `_compute_indices` passa a ler um mapa de bandas e uma escala por sensor
    (`_GEE_BANDS[sensor]`, `_GEE_SCALE[sensor]`) em vez dos fixos.
  - Os índices e as bandas aceitos são os mesmos do Landsat (NDVI, EVI, SAVI, kNDVI, NBR, NDMI,
    NDWI, MNDWI, TC). O NDFI fica recusado no Sentinel-2: os endmembers de Souza (2005) são do
    Landsat.
- **As bandas cruas.** Sem `indices`, saem as seis bandas pelos nomes do sensor. A saída usa os
  nomes de papel (`blue`…`swir2`) nos dois sensores, para que o mesmo código leia as duas.
- **Os duplicados.** A coleção do Sentinel-2 no GEE tem a mesma tomada em mais de um granule
  (sobreposição de tiles MGRS) e às vezes em mais de um baseline. Para o `dense`, juntar por data
  (mosaico do mesmo dia e órbita) antes do `toBands()`, para que uma tomada seja uma banda só. O
  medoide e as STM, a princípio, não precisam: o duplicado conta duas vezes na mediana e nos
  percentis, mas é uma tomada repetida, então pesa pouco. Medir numa área de sobreposição de
  tiles e decidir pelo número. Documentar o que ficar.
- **A área.** `resolve_roi` aceita um tile MGRS (`'33UUU'`), com a pegada tirada de uma cena
  `S2_SR_HARMONIZED` filtrada por `MGRS_TILE`, como o WRS-2 faz hoje com uma cena C2. O WRS-2
  continua só para o Landsat, e o MGRS para o Sentinel-2 e o HLS S30. Um código de um sensor
  passado ao outro é um erro claro, não uma busca vazia.
- **A resolução.** `scale=` explícito, com padrão de 10 m no Sentinel-2 e 30 m no Landsat e no
  HLS. O `downloader` já divide o pedido em blocos e cai para o Drive quando precisa. A 10 m, uma
  área do tamanho de uma cidade vai pelo Drive: avisar com a estimativa do tamanho antes.
- **Os arquivos.** `<sensor>_medoid_<ano>.tif`, `<sensor>_stm_<ano>.tif`,
  `<sensor>_dense_stack.tif` e `<sensor>_dates.csv`. No Landsat ficam os nomes de hoje
  (`landsat_*`, `ccdc_dates.csv`), para não quebrar scripts.

### 30c, as máscaras do Sentinel-2: Cloud Score+ e SCL (`cloud=`) — **Feito**

Implementado em `zeit.gee.harmonization`: `apply_sentinel2_cs_plus_mask`, `apply_sentinel2_scl_mask`, `apply_sentinel2_mask` e `get_sentinel2_collection` com `cloud="cs_plus"` (padrão, `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`, `cs_cdf >= 0.60`), `"scl"` (classes unificadas de `zeit._qa.SCL_CLASSES`, `7` mantida, `< 3` e `> 11` removidas) e `"both"`. Upgrade automático de `"cs_plus"` para `"both"` com um único `UserWarning` quando `mask=` explícito pede `"snow"` ou `"water"`, e `mask="none"` restringindo apenas à faixa válida do SCL. `QA60` omitido (lacuna no GEE de 2022-01-25 a 2024-02-28). Testes offline em `tests/test_gee_sentinel2.py`.

- **`cloud="cs_plus"` (padrão no Sentinel-2).** `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`, ligado
  a cada cena pelo `system:index` (`linkCollection`).
  - Ele dá duas bandas de 0 a 1, "quanto o pixel está limpo": `cs` (pela própria cena) e
    `cs_cdf` (pela distribuição temporal do pixel).
  - `cs_band="cs_cdf"` por padrão, e `cs_threshold=0.60`, o valor que o guia do GEE sugere.
    Conferir os dois no catálogo e no artigo (Pasquarella et al. 2023, CVPR Workshops) antes de
    fixar.
  - Com o Cloud Score+, a nuvem e a sombra saem juntas numa nota só: não há classes separadas.
- **`cloud="scl"`.** As mesmas classes dos construtores do STAC (`SCL_CLEAR = [4, 5, 6, 7, 11]`),
  para comparar com o Planetary Computer pixel a pixel.
- **`cloud="both"`.** Pixel limpo pelos dois. Útil porque o SCL marca a neve (11), a água (6) e a
  saturação (1), que o Cloud Score+ não separa.
- **O `QA60` fica de fora.** As bandas de nuvem do L1C ficaram vazias em parte de 2022-2024 no
  GEE. Conferir no catálogo e citar.
- **O que vem das outras fases.**
  - O `mask=` da 28a (neve, água) se aplica ao SCL e ao Fmask do HLS. Com o Cloud Score+ sozinho,
    `"snow"` e `"water"` pedem o SCL junto: o `cloud="cs_plus"` com `mask` que inclua neve vira
    `"both"`, com um aviso.
  - O `buffer=` da 28c vira um `focal_max` sobre a máscara de cada classe, no servidor. Com o
    Cloud Score+, sobre o "não limpo" inteiro. Em metros, pela escala de saída.
- **Testes.**
  - Pelo `FakeEE`: o `linkCollection` com o `system:index`, a banda e o limiar certos; as classes
    do SCL; o `"both"`; o buffer como `focal_max` com o raio em pixels.
  - Uma comparação real, fora do CI (precisa de conta), numa área pequena: a fração de pixels
    mascarados por `cs_plus`, `scl` e `both`, e a STM de um ano com cada uma, ao lado da mesma
    STM do Planetary Computer com o SCL. É o número que diz quanto o Cloud Score+ vale.

### 30d, o HLS (`sensor="hls"`) — **Feito**

- **As coleções.** `NASA/HLS/HLSL30/v002` e `NASA/HLS/HLSS30/v002` (IDs e bandas conferidos no catálogo oficial STAC do GEE em `earthengine-stac.storage.googleapis.com`). Juntas, uma série só a 30 m, com o ajuste de banda e o BRDF do HLS já aplicados. É o mais próximo do que o FORCE faz ao misturar os sensores.
- **As bandas por papel:**
  - L30: B2, B3, B4, B5 (nir), B6, B7;
  - S30: B2, B3, B4, B8A (nir), B11, B12.

  Conferido no catálogo do GEE: ambas as coleções já vêm com a escala `0.0001` aplicada na ingestão (`gee:scale` ausente; visualização usa `min: 0.01, max: 0.18`), então `_GEE_SCALE["hls"] = (1.0, 0.0)` (sem multiplicar por `1e-4`).
- **A máscara.** O `Fmask` do HLS com os bits que os construtores do STAC já usam (`hls_fmask`: cirro 0, nuvem 1, adjacente 2, sombra 3, neve 4, água 5; preenchimento `255` sempre removido), via `mask=`. (`buffer=` fica para quando a 28c entrar no GEE.)
- **O sensor de cada data** fica na propriedade `hls_sensor` (`"L30"` ou `"S30"`) e na coluna `Sensor` de `hls_dates.csv`, para quem quiser separar depois.
- **Testes:** `tests/test_gee_hls.py` cobre mapas de bandas, propriedade `hls_sensor`, união das duas coleções ordenada no tempo, máscara `Fmask` pelo `FakeEE`, ausência de multiplicação por `1e-4`, `NDFI` liberado, `hls_dates.csv` com `Sensor`, validações antes do EE e receita `gee_tiles`.

### O medoide anual do GEE estava errado (achado e corrigido em 2026-12-22, na 3.15.0)

- O `create_annual_medoid` ordenava com `sort('distance')`, que ordena imagens por uma propriedade, e a distância era uma banda.
  O resultado era a última observação limpa do ano. O dia 31 de dezembro também ficava de fora.
- Confirmado no Earth Engine (Landsat 2023, 60 x 60 pixels, 154 imagens): antes, 100 % iguais à última limpa e 0 % ao medoide.
  Agora, `qualityMosaic`: 100 % iguais à observação mais próxima da mediana do próprio GEE.
- A mediana do GEE não é a do numpy (diferença média de 50 DN do Landsat): o medoide coincide com o calculado em numpy em 77 % dos pixels.
- `tests/test_gee_medoid.py` calcula em numpy com as regras do GEE e falha no código antigo. Os testes de antes só simulavam as chamadas.
- O `end_date` do GEE também era exclusivo (o `filterDate`): com `"2023-12-31"`, o dia 31 ficava de fora. Agora é inclusivo, como no STAC.

### As duas medições no Earth Engine (2026-12-22, na 3.15.0) — **Feito**

`benchmarks/vs_references/gee_sentinel2.py`, duas áreas de 2 x 2 km (Cerrado e leste da Alemanha), 2023. A tabela está no tutorial.

- **Máscaras:** `cs_plus` mascara 29 % / 68 %, `scl` 33 % / 72 %, `both` 35 % / 76 %. Sem máscara de referência, isto não diz qual é a certa.
- **Duplicados:** 146 imagens são 73 passagens no Cerrado e 438 são 145 na Alemanha. Na Alemanha o número de cópias varia com a órbita
  e enviesa as métricas (p10 do NDVI: 0,021 em média). Decisão: juntar os granules também em `annual` e `stm`. Em blocos de
  512 x 512 foi mais rápido que sem juntar (20 s contra 59 s, 21 s contra 78 s, 35 s contra 55 s; o quarto caso não terminou).
- **Defeitos que os testes simulados não viam, corrigidos:** a banda `_zeit_clear` (o GEE recusa nomes que começam com `_`, então o
  `noise=` nunca funcionou de verdade), o `deduplicate_by_date_orbit` sem memória para um ano (agora um `Join`, resultado idêntico
  num mês) e a consulta vazia do STAC com `cloud_cover_max=100`.
- **Contra o Planetary Computer com a SCL:** o NDVI mediano difere 0,045 (Cerrado) e 0,020 (Alemanha) em média. Causas achadas no
  Cerrado: lá o Zeit usa a B08 e no GEE a B8A (com a B8, de 0,041 a 0,031 em junho e julho); o Planetary Computer guarda também os
  produtos reprocessados (40 itens para 24 pares de data e tile), e nem eles nem os tiles sobrepostos são juntados (37,7 contra 11,5
  observações por pixel). Numa cena só, as médias das bandas diferem até 0,7 %: não há erro de escala. O resto é compatível com a
  reamostragem de 10 para 20 m, não isolada.
- **Construtores do STAC, uma data por passagem — Feito** (`merge_granules=True` por padrão; `False` volta ao antigo). Fica o último
  processamento de cada cena (chave: plataforma, tile e início da faixa do `s2:datastrip_id`, que separa as passagens partidas em dois
  produtos) e os granules do mesmo `s2:datatake_id` viram uma data. Em 2023: 240 cenas viram 72 passagens no Cerrado e 695 viram 145
  na Alemanha. No Earth Search de 2020 toda cena também vinha repetida.
  - Contra o GEE com a SCL, a diferença de observações por pixel caiu de 117 para 0,7 (Cerrado) e de 142 para 3,6 (Alemanha). O NDVI
    mediano foi de 0,045 a 0,038 no Cerrado (0,025 com a B8A nos dois) e de 0,020 a 0,023 na Alemanha.
  - Na Alemanha o p10 (0,047 a 0,060) e o std (0,016 a 0,039) ficaram mais longe. Parte é a ordem: o GEE mascara antes de juntar, e um
    pixel limpo em um só dos granules entra (juntar antes: 0,049 e 0,035). O resto pode ser a SCL do produto reprocessado, não isolado.
- **A ordem no GEE — Feito:** o `get_sentinel2_collection` junta os granules antes de mascarar (`merge_granules=True`), como os cubos
  do STAC. Com `buffer=100` e um tile só, o resultado é idêntico com e sem juntar, nas duas máscaras. A tabela do tutorial é desta ordem.
- **Landsat e HLS, uma data por passagem — Feito (2026-12-26):** `merge_granules=True` vale também para os rows vizinhos do Landsat e os
  tiles do HLS, no STAC e no GEE (`get_harmonized_collection`, `get_hls_collection`), sempre antes da máscara.
  - **A chave não é o dia UTC**, que muda no meio da passagem no leste da Austrália. STAC: plataforma, path e cenas a até 20 min (o HLS
    S30, pelo início do datatake no id). GEE: plataforma, path e dia solar do path. Conferido lá: 11 pares de cenas cruzam 00:00 UTC, 0 partidos.
  - **O fill do QA:** fora da cena o `QA_PIXEL` chega como 1, não vazio, e taparia a cena de baixo. No `Fmask` inteiro, 0 é "limpo" e também
    fill: só conta como fill onde as outras bandas são 0.
  - **No GEE, 2023, numa sobreposição da Alemanha:** Landsat, 143 cenas são 84 passagens (45,7 para 27,8 observações limpas por pixel); HLS, 443
    são 161 (109,5 para 39,8). Em 4 passagens do Landsat, 240.000 valores, 0 diferentes da última cena por cima.
  - **No Planetary Computer, junho de 2023:** Landsat, 16 cenas são 8 datas; HLS, 48 são 16. Nenhum pixel perdido.
- **`load_raster` com duas imagens na mesma data — Feito (2026-12-26):** um stack `dense` do GEE com Landsat 7 e 9, ou L30 e S30, no mesmo dia
  abria quase todo NaN, e um GeoTIFF do `save_raster` com data repetida não abria. Agora cada imagem é um passo e a data se repete, como no NetCDF.
  - O número de bandas por imagem sai dos nomes, não de "uma imagem por data". Se os nomes não se repetem entre as datas, há um aviso.
  - Downloads reais (Alemanha, junho e julho de 2023): Landsat 18 imagens e HLS 26, 2 datas repetidas em cada, pixels e datas iguais ao arquivo.
  - Sem data repetida nada muda: 6.000 conjuntos de nomes, 0 diferentes do leitor antigo.
  - O `smooth` ainda exige datas distintas (também com o cubo do STAC).

### O que não entra

- **Landsat e Sentinel-2 nativos misturados** (`sensor=["landsat", "sentinel2"]`). Sem o ajuste de
  banda, a série mistura reflectâncias diferentes. Quem quer os dois usa o HLS. Se aparecer
  demanda, o `bandpass_adjust` do Zeit levado ao GEE é outra fase.
- **O Cloud Score+ nos construtores do STAC.** Não está no Planetary Computer nem no Earth Search.

### Ordem

1. 30a, pequena, é uma correção. Pode ir junto com a 28a.
2. 30b e 30c, juntas: o Sentinel-2 sem uma máscara boa não serve.
3. 30d, que reusa o mapa de bandas por sensor da 30b.
4. **28c (buffer) e 28d (filtro de ruído) no GEE — Feito.**
   - **28c (`buffer=` no servidor):** `focalMax(radius=r, kernelType="circle", units="pixels")` em `zeit/gee/harmonization.py` para Landsat (`QA_PIXEL` bit 3, não bit 1), Sentinel-2 (`SCL` por classe, `cs_plus` no `cs_clear.Not()`, `both`, upgrade automático com `UserWarning` para dict contendo `snow`/`water`) e HLS (`Fmask` bit 1, não bit 2); exposto em `download_gee_timeseries`, `download_gee_timeseries_drive` e `gee_tiles` (omitido da receita quando `None`/`0`). `buffer=None`/`0` não emite `focalMax`.
   - **28d (`noise=(above, below)` local no `dense`):** `keep_clear_band=True` baixa as bandas sem máscara + `_zeit_clear` (e a banda azul se não pedida) para um `.unfiltered.tif` temporário, roda `zeit._tsa._noise_block_counts` localmente na refletância azul × 10000 (`arithmetic="force"`), grava o GeoTIFF final só com as bandas pedidas e tags `ZEIT_NOISE`, `ZEIT_NOISE_REMOVED`, `ZEIT_NOISE_RESTORED`, e remove o temporário no `finally`. Recusado com `ValueError` em `annual` e `stm`.
   - Testes offline e em GeoTIFF sintético em `tests/test_gee_buffer_noise.py`.

### Documentação

- O tutorial `gee-downloads.md` ganha uma seção por sensor, com a escolha da máscara e o aviso de
  tamanho a 10 m.
- O `docs/api` ganha `sensor=`, `cloud=`, `cs_band=`, `cs_threshold=` e `nir=`.
- A mudança da máscara do Landsat (30a) é dita na página da versão.

## Fase 31: uma máscara de QA só, ligada por padrão (pedido de 2026-12-18) — **Feito** (3.13.0)

Pedido: mascarar neve, água, sombra etc. por padrão em todas as funções, no Zeit e no Janus, de
preparação e de download; quem não quiser mascarar tem que dizer isso explicitamente.

**A decisão:**
- Padrão: **nuvem, sombra, cirro e neve**, mais os pixels sem dado (sempre).
- **A água fica fora do padrão.** Mascarar água esconde áreas queimadas que o Fmask e o Sen2Cor
  chamam de água, reservatórios, cheias, arroz irrigado, rios que mudam de lugar e os índices de
  água. Quem quer, usa `mask=("cloud", "shadow", "cirrus", "snow", "water")`.
- Desligar só explicitamente: `mask="none"` (ou lista vazia) mascara só os pixels sem dado;
  `apply_cloud_mask=False` nos construtores do STAC nem carrega a banda de QA.
- Os algoritmos com lógica própria de QA mantêm a original: `ccdc`, `sccd`, `run_ccdc*` (códigos
  do Fmask de `qa_to_fmask`, que não muda), `tmask`, `coded` (`cloud_threshold`), a regra
  `"force"` e `level2` / `load_level2_series` / `level2_series` (o `SCREEN_QAI` do FORCE), as
  funções de pesos `qc_*`, o `clear=` do `sentinel2_resmerge` e os `weights` de fenologia e
  suavização.

**As quatro convenções que isto substitui:**
- `qa_mask`: `"landsat_c2"` sem cirro e sem exigir o bit de claro; `"scl"` só com 4, 5 e 6;
  `"hls_fmask"` com os bits 1 a 4; `"fmask"` com 0 e 1.
- Os construtores do STAC: nuvem, sombra, cirro e fill, com a neve clara.
- `build_time_series`: sem máscara por padrão.
- O GEE: só os bits 3 e 4 do `QA_PIXEL`.

**As classes (iguais em toda função):**

| Classe | Landsat C2 `QA_PIXEL` | Sentinel-2 SCL | HLS Fmask | Códigos do Fmask |
| :--- | :--- | :--- | :--- | :--- |
| sempre | bit 0 (fill) | 0, 1, 2 | 255 | 255 e códigos > 4 |
| `cloud` | bits 1 e 3; o bit 6 (claro) tem que estar ligado | 8, 9 | bits 1 e 2 | 4 |
| `shadow` | bit 4 | 3 | bit 3 | 2 |
| `cirrus` | bit 2 | 10 | bit 0 (reservado no HLS v2.0) | |
| `snow` | bit 5 | 11 | bit 4 | 3 |
| `water` | bit 7 | 6 | bit 5 | 1 |

O SCL 7 (não classificado) continua claro.

**Por função (antes → agora):**
- `qa_mask`: `"landsat_c2"` também mascara cirro e exige o bit de claro; `"scl"` mantém o 7;
  `"hls_fmask"` também mascara o bit 0; `"fmask"` não muda. Ganha `mask=`; `"nonzero"` e
  `"force"` não mudam e não aceitam `mask`.
- `load_raster(..., qa=, qa_rule=)`: ganha `mask=`, só com `qa=`.
- `build_time_series`: passa a mascarar por padrão quando a coleção tem banda de QA conhecida (MODIS
  e Sentinel-1 ficam como estão, sem aviso); com `dtype` inteiro, os números digitais mascarados
  viram 0, o sem-dado do cubo inteiro, em vez do erro de antes.
- `build_annual_composites`, `build_spectral_temporal_metrics`, `stac_tiles`: passam a mascarar a
  neve.
- `download_gee_timeseries`, `download_gee_timeseries_drive`, `get_harmonized_collection`,
  `apply_cloud_mask` e `gee_tiles`: da regra dos bits 3 e 4 para a mesma do STAC (também fill,
  nuvem dilatada, cirro e neve). Isto fecha a 30a.
- Para chegar perto dos resultados antigos: `mask=("cloud", "shadow", "cirrus")` reproduz a regra
  dos construtores do STAC da 3.12 para Landsat e SCL; `build_time_series(..., apply_cloud_mask=False)`
  o padrão antigo, sem máscara.
- Os tiles em cache da 3.12 são refeitos: a chave da receita inclui a versão do Zeit.

**Documentação:** a seção "Zeit 3.13: one cloud mask" de `docs/getting-started/migrating.md`, a
tabela única de classes em `docs/api/data.md` e os tutoriais do STAC e do GEE.

**No Janus: feito na 1.31.0 (2026-12-18).** A mesma convenção, ligada por padrão onde uma banda de
qualidade mascara observações. As classes são escolhidas no painel Display, no composto do STAC, no
MCP (`qa_mask`, `composite.mask`) e no CLI (`mask=`). Os scripts do *Copy Python* que mascaram por QA
pedem `zeit-cdts>=3.13`.

## Fase 32: correção atmosférica do CBERS-4A WPM (proposta de 2026-12-19) — **viabilidade medida (2026-12-23), implementação só se pedida**

**Não começar sem pedido explícito do usuário** (2026-12-19: "registrar, mas não começar com a
implementação agora"). A regra de seguir sozinho para a próxima fase não vale aqui.

Continuação da seção "CBERS-4A WPM: fusão e correção atmosférica" acima, que traz o que se achou: as
curvas de resposta espectral públicas do INPE e o `<absoluteCalibrationCoefficient>` no XML de cada banda.
Objetivo: reflectância de superfície das quatro bandas de 8 m (e da pan) do `CB4A-WPM-L4-DN-1` (o L4, já
ortorretificado; o L2 só se o L4 faltar), com o motor de transferência radiativa da Fase 23, que não depende
do sensor. Depois, a fusão com `zeit.pansharpen` sobre as bandas já corrigidas.

**Onde está cada peça:**

| Peça | Situação |
| --- | --- |
| DN → radiância → TOA | coeficientes no XML e curvas do INPE; falta o leitor do XML |
| Transferência radiativa | o motor da 23g; faltam as tabelas do WPM (`tools/gen_radtran_tables.py`) e o WPM em `Mission` |
| Ozônio, topografia | reaproveitáveis |
| Vapor d'água | externo, como no Landsat do FORCE; pesa pouco (só o NIR) |
| Máscara de nuvem | método novo: o Fmask precisa de SWIR e térmico |
| Aerossol | o ponto crítico: sem SWIR, o DDV do FORCE não se aplica |

**O aerossol.** Três caminhos: (1) AOD externo (CAMS ou MERRA-2), simples e robusto, mas a 0,4°-0,5°, erra
em queimada e pluma local; (2) referência de superfície de outro sensor: a reflectância de superfície do
Sentinel-2 ou do HLS em alvos estáveis (vegetação densa, água) numa data próxima, invertendo o AOD que a leva
ao TOA medido pelo WPM; (3) os dois juntos: o CAMS dá o valor inicial e o tipo de aerossol, a referência
ajusta a espessura localmente. A escolha é o (3). O (2) também confere a calibração, que é de 2019-12-20 e
talvez não acompanhe o envelhecimento do sensor.

**Expectativa:** em dia limpo, perto de um Landsat corrigido (0,01 a 0,02 de reflectância no visível);
com aerossol alto ou heterogêneo, pior, sobretudo no azul; NIR e NDVI saem bem. O efeito de adjacência pesa
mais a 8 m do que a 30 m: conferir o tratamento do FORCE nessa escala. Validação contra o Sentinel-2 L2A do
mesmo dia ou de um dia próximo (revisita do WPM: 31 dias; em um ano de cenas sobram coincidências).

**Os passos:**

- **32a: leitor do XML e reflectância TOA.** `absoluteCalibrationCoefficient`, `sunPosition`, horário,
  `gain`; o ESUN de cada banda integrado das curvas do INPE (as curvas entram no repositório, CC BY 4.0, com
  a atribuição em `THIRD_PARTY_NOTICES.md`). Conferir contra o TOA do Sentinel-2 ou do Landsat do mesmo dia:
  isso decide a convenção (L = coef x DN ou L = DN / coef) e a unidade, e mede o viés da calibração.
  **Se o 32a não fechar, o resto não vale a pena.**
- **32b: tabelas de transferência radiativa do WPM** a partir das curvas, e o WPM como `Mission`.
- **32c: correção com o AOD do CAMS** (e o vapor externo); comparação com o Sentinel-2 L2A.
- **32d: inversão do AOD pela referência do Sentinel-2 ou do HLS** em alvos estáveis; comparação de novo.
- **32e: máscara de nuvem sem SWIR** (própria, a definir; ver se o INPE tem uma).
- **32f: fusão** com `zeit.pansharpen` sobre as bandas corrigidas, e a documentação (tutorial e API).

### A viabilidade, medida (2026-12-23, a pedido do usuário; protótipo em Python, nada no pacote)

**Vale a pena, desde que comece pela recalibração.** Amostra: 92 cenas de 2021 a 2026 com um Sentinel-2 do mesmo dia,
quase sempre a menos de 40 minutos; janelas de 5 km, blocos homogêneos de 80 m, referência o L2A do Sentinel-2. A
calibração de cada cena foi ajustada sem as cenas da mesma data. RMSE mediano da reflectância:

| Método | azul | verde | vermelho | NIR | NDVI |
| --- | --- | --- | --- | --- | --- |
| TOA, coeficiente do INPE | 0,061 | 0,028 | 0,022 | 0,040 | 0,150 |
| Transferência radiativa + CAMS, coeficiente do INPE | 0,011 | 0,008 | 0,012 | 0,021 | 0,064 |
| Transferência radiativa + CAMS, recalibrado | 0,006 | 0,006 | 0,007 | 0,017 | 0,026 |
| Transferência radiativa + MAIAC, recalibrado | 0,006 | 0,006 | 0,007 | 0,016 | 0,023 |
| Transferência radiativa + AOD invertido (32d), recalibrado | 0,006 | 0,006 | 0,006 | 0,017 | 0,021 |
| Sem física: reta por cena contra um Sentinel-2 de outra data (8 a 45 dias) | 0,006 | 0,006 | 0,009 | 0,018 | 0,031 |
| Piso: reta contra o Sentinel-2 do mesmo dia | 0,002 | 0,003 | 0,004 | 0,011 | 0,010 |

- **A convenção é L = DN x coef**, em W/m2/sr/um. O L4 casa com o Sentinel-2 a ~10 m na maioria das cenas.
- **O coeficiente do INPE não basta.** É o mesmo desde dezembro de 2019. Ajuste contra o Sentinel-2 (azul, verde, vermelho,
  NIR): ganho sobre o nominal em 2025,0 de 1,13 / 1,12 / 1,16 / 1,16; deslocamento de -32 / -19 / -28 / -28 DN; deriva de 2,2 /
  2,4 / 2,8 / 1,8 % ao ano. Um ajuste só com 2025-2026 erra ~0,02 em 2021: a deriva tem de entrar.
- **2020 fica de fora:** outros estágios e ganhos do detector (`stages` 0x51, 0x23, 0x53), e o XML da AWS não traz o coeficiente.
- **Contra a reta sem física:** empate no azul, no verde e no NIR; melhor no vermelho (67% das cenas) e no NDVI (68%). A
  diferença cresce onde a superfície mudou entre as datas (31 cenas): vermelho 0,007 contra 0,015.
- **Aerossol:** com AOD acima de 0,25 (só 12 cenas) o CAMS sozinho erra 0,017 no azul; o MAIAC (1 km), 0,007. Preferir o MAIAC.
- **Não testado:** fumaça densa, o pixel de 8 m (adjacência), a pan, a máscara de nuvem. O L2A não é verdade de campo, e a
  recalibração foi feita contra ele: parte do acordo vem daí.
- **Dados:** a AWS (`brazil-eosats`, pública, sem conta) tem os L4 em COG, quase tudo de 2025 em diante; o INPE tem o resto, em
  tiras de uma linha, lento, e responde 429 a leituras paralelas. O INPE publica SR da MUX e da WFI, ainda não da WPM.

**Ordem sugerida se for implementada:** 32a com a recalibração por data (ganho, deslocamento e deriva), 32b, 32c com o MAIAC e o
CAMS de reserva; a 32d por último, pois ganha pouco sobre o MAIAC; a 32e é obrigatória antes de publicar.

## Fase 33: Sentinel-1, da leitura ao mapa de mudança (pedido de 2026-12-23) — 33a a 33e **Feito** (3.16.0)

Objetivo: carregar uma órbita, filtrar o speckle, detectar a mudança e exportar, com as mesmas funções de
sempre. O radar vê através das nuvens, e a série regular dele completa a óptica onde chove o ano todo.

**O que já existe:** `zeit.omnibus` e `zeit.estimate_enl` (iguais ao `sar_seqQ.py` do Canty), o
`build_time_series` com a coleção `sentinel-1-rtc` do Planetary Computer e as bandas VV e VH no Presto.

**O que se achou antes de começar (2026-12-23):**
- `build_time_series` com Sentinel-1 e o `cloud_cover_max=30` do padrão não acha nenhuma cena: as cenas de
  radar não têm `eo:cloud_cover`, e o filtro tira todas (0 de 15 no Planetary Computer, na RTC e na GRD, e 0 de
  15 no Earth Search). O exemplo do tutorial do STAC não roda como está. Conferir o MODIS, que pode ter o mesmo.
- Os dois catálogos filtram por `sat:relative_orbit` e `sat:orbit_state` no servidor.
- O Earth Search tem a `sentinel-1-grd`, ao contrário do que o tutorial diz; mas é a GRD crua (uint16, sem
  calibração nem correção de terreno). O caminho recomendado continua a RTC do Planetary Computer.
- Uma passagem é cortada em fatias (`s1:slice_number`) com o mesmo `s1:datatake_id`: uma área na emenda recebe
  duas "datas" separadas por segundos.

### Regras da fase

- Filtros, médias e razões são feitos em **potência linear**, nunca em dB. O dB só entra na saída ou quando um
  algoritmo o pede.
- Uma série é de **uma órbita relativa e uma passagem**; misturar é permitido, com aviso.
- Cenas reais só de fontes gratuitas. No máximo 8 threads.
- Cada etapa termina com testes, a comparação com a referência (onde há uma), a documentação do site, a nota do
  que foi feito aqui e um commit. Push, tag e versão, só a pedido.

### 33a: a leitura (`build_time_series`) e o dB — **Feito** (2026-12-23)

- `relative_orbit=` (número, ou `"auto"` para a órbita e passagem com mais datas) e `orbit_state=`
  (`"ascending"` ou `"descending"`), filtrados no servidor quando dá. Sem eles, se vierem várias
  combinações, um aviso com a contagem de cada uma.
- O filtro de nuvem não se aplica às coleções de radar (corrige o bug acima).
- As fatias de uma passagem viram uma data só (o `merge_granules` que já existe para o Sentinel-2).
- `dtype` inteiro com a RTC (float) e `tiles=` com Sentinel-1 são erros claros, não resultados errados.
- `zeit.to_db` e `zeit.from_db`: potência linear para dB e de volta; o que não é positivo vira NaN.
- **Aceite:** a série de Rondônia do benchmark do omnibus, feita à mão com `odc.stac`, sai do
  `build_time_series` com as mesmas datas e a mesma órbita; duas fatias viram uma data numa área de emenda.

**O que foi feito:**
- Além do filtro de nuvem, a máscara padrão pedia a banda `SCL` do Sentinel-2 ao Sentinel-1 (qualquer nome com
  "sentinel"). Corrigido.
- O MODIS tinha o mesmo problema (0 de 14 cenas na `modis-13Q1-061`, 0 de 26 na `modis-09A1-061`). Uma busca
  vazia é refeita sem o filtro, e vale se nenhuma cena tiver `eo:cloud_cover`.
- `build_annual_composites`, `build_spectral_temporal_metrics` e `stac_tiles` leem inteiros crus e recusam o
  Sentinel-1 com um erro claro. Os compostos dele são da 33c. A GRD crua avisa.
- **Em cenas reais** (Planetary Computer, órbita 83 descendente, Rondônia): 9 datas de 9, e VV e VH de três datas
  iguais, pixel a pixel, à leitura direta dos COGs com o rasterio (sem `odc.stac`, que não está instalado). Numa
  emenda de fatias (24/06/2021), as duas metades, com 47% e 53% de vazio, viram uma data sem vazio. A mistura de
  órbitas só foi conferida no catálogo simulado dos testes.

### 33b: o filtro de speckle (`zeit.speckle_filter`) — **Feito** (2026-12-23)

- Em Rust (`zeit-core/src/speckle.rs`), sobre `(time, band, y, x)`, com NaN e bordas tratados.
- `method="quegan"`: o multitemporal de Quegan e Yu (2001), que usa as outras datas para reduzir o speckle quase
  sem perder resolução. Será o padrão para séries.
- `method="lee"` (Lee 1980) e `method="refined_lee"` (Lee 1981, janelas alinhadas às bordas), espaciais, por data.
- Conferir: a potência média se conserva; o ENL sobe numa área homogênea; as bordas ficam; e a comparação com
  uma implementação de terceiros em caixa-preta (candidatas: `gee_s1_ard` de Mullissa et al. 2021 e o
  `findpeaks`; licenças a confirmar antes de usar).
- Avisar na documentação: o `omnibus` supõe o speckle original. Série filtrada não entra nele.

**O que foi feito:**
- Os três filtros em Rust, com as janelas só nos pixels válidos e truncadas na borda da imagem. Por blocos (dask) o
  resultado tem os mesmos bits que em memória.
- **Contra o `gee_s1_ard`** (MIT), rodado como está no Earth Engine, numa cena de Rondônia (51.200 valores): o Lee
  difere no máximo 1,5e-7 e o Quegan 2,4e-7 (`benchmarks/vs_references/gee_speckle.py`).
- **Refined Lee, um erro da referência corrigido:** para escolher o lado da borda ela compara diferenças com
  sinal, não os valores absolutos. A direção é a mesma do Zeit em todos os pixels, mas a janela fica do outro lado da
  borda sempre que o contraste tem um dos dois sinais: 49,2% dos valores. Em degraus sintéticos de 10 dB, o erro relativo a
  até 3 pixels da borda é de 0,31 a 0,37 no Zeit e de 0,32 a 1,56 nela. O peso negativo dela também é limitado a
  zero (0,58%). Fora desses casos, a diferença máxima é 1,5e-7.
- 30 datas x 2 bandas x 1000 x 1000, 8 threads: Quegan 0,23 s, Lee 0,23 s, refined Lee 1,8 s.
- O `omnibus` avisa se a série foi filtrada. A checagem de dB dele e a do filtro leem só um bloco de um cubo
  preguiçoso; antes, a do `omnibus` lia os blocos de várias datas pela rede só para validar.
- `cargo clippy` acusa 3 erros antigos em `parallel.rs` e `tsa/interp.rs`, não mexidos aqui.

### 33c: índices e compostos — **Feito** (2026-12-23)

- Razão VH/VV e RVI de polarização dupla (`4 VH / (VV + VH)`), pelo caminho dos índices que já existe.
- Compostos por período (mês, trimestre, ano), com a média em potência linear e a contagem de datas; é a entrada
  regular para CCDC, BFAST, fenologia, classificação e Presto.
- Tutorial novo: de uma área e um período até o mapa de mudança.

**O que foi feito:**
- `VHVV` e `RVI` no `compute_indices`, em potência linear: dB é recusado (pelo `units` ou, na memória, pela mediana
  negativa) e o que não é positivo conta como faltante. Pedidos a uma fonte óptica (Earth Engine,
  `build_spectral_temporal_metrics`), dão um erro claro.
- Os compostos entraram no `regularize_time_series`, sem função nova: `method="mean"` (recusa dB) e `count=True`, que
  põe a contagem de observações na coord `n_obs`. Os outros métodos dão os mesmos resultados de antes.
- **O índice vem depois da média.** Na série real sem filtro, a mediana de VH/VV é 0,275 pela razão das médias mensais e
  0,304 pela média das razões das datas: o speckle a enviesa em 10%.
- Tutorial novo, `docs/tutorials/sentinel1.md`. Os blocos dele rodaram inteiros em dado real (Rondônia, órbita 83
  descendente, 46 datas de 2021-06 a 2022-06, 13 s). A média de julho confere com o numpy a 2e-7.
- O `ccdc` ficou fora do tutorial: ele espera reflectância x 10000 com `valid_range`.

### 33d: Earth Engine (`sensor="sentinel1"`) — **Feito** (2026-12-23)

- `COPERNICUS/S1_GRD_FLOAT` (linear), modo IW, com VV e VH, `relative_orbit=` e `orbit_state=` como na 33a, e a
  média em potência linear. É sigma0 sem o achatamento do terreno: dizer isso na documentação.
- Opções que não fazem sentido para o radar (`mask`, `cloud`, `harmonize`, `noise`) são erros claros.

**O que foi feito:**
- `sensor="sentinel1"` no `download_gee_timeseries`, no `download_gee_timeseries_drive` e no `compute_stm`, com
  `relative_orbit=` e `orbit_state=` como na 33a. As fatias de uma passagem são juntadas por join. Máscara, `noise` e as
  outras opções ópticas dão erro. O `gee_tiles` recusa o sensor.
- O composto anual é a **média** em potência linear, não o medoide, e o índice sai da média. Ano sem passagem: aviso, sem
  arquivo.
- É sigma0 sem achatamento do terreno, dito nos docs: em relevo, usar a RTC do Planetary Computer.
- **Conferido no Earth Engine** (Rondônia, 2021-06 e 07, órbita 83 descendente, 9 datas): uma data com duas fatias é
  igual ao `computePixels` direto (396.894 valores, 0 diferentes); média anual contra numpy, 6e-8 relativo; `RVI_mean`,
  1e-7. O caminho do Drive só foi testado com simulação.
- **A emenda das fatias** fica com uma linha de ~1 px sem dado (0,24% da área do teste): o Earth Engine não tem valor ali.
  Não é preenchida.
- **Bug antigo achado no caminho:** o `load_raster` lia o id da cena, que o Earth Engine põe no nome das bandas, como parte
  da banda. Uma pilha densa com ids diferentes abria quase toda NaN (9 datas x 18 bandas em vez de 9 x 2). Corrigido em
  `_time.py` para todos os sensores.

### 33e: o Sentinel-1 no `load_force_ard` — **Feito** (2026-12-23)

- As entradas de radar do `sensors.json` do FORCE, que hoje o `_force_prm.py` recusa (`_RADAR`). Ver no código do
  FORCE como ele lê esses arquivos (nome do produto, escala, sem QAI) antes de definir a API.
- **Aceite:** a TSS do `force-higher-level` igual à do Zeit num ARD de radar.

**O que foi feito:**
- `load_force_ard` lê o radar: arquivos `SIG`, sem arquivo de qualidade, com `product=` e `quality=` novos
  (`PRODUCT_TYPE_MAIN` e `PRODUCT_TYPE_QUALITY`). Como no FORCE, o nodata de **qualquer banda lida** derruba a observação.
  A leitura óptica não mudou.
- Os `.prm` da TSA com sensores de radar rodam no `zeit.force_tsa` (INDEX = VV, VH, HH ou HV).
- O FORCE não define a escala do ARD de radar: o cubo sai com os valores do arquivo, sem `attrs["scale"]`. Ele grava
  `Scale = 10000` também nos produtos de radar, o que é falso ali: o Zeit deixa o campo de fora.
- **Comparação** (`force_radar.sh` e `force_radar.py`, cubo sintético de 60x60, 122 datas, S1AID e S1BID): **TSS idêntica**
  em todas as configurações, com e sem o filtro de ruído. Com RBF, TSI, STM e dobras diferem em 1 em poucos valores (9 e
  13 de 162.000 na TSI), pelo float32 do FORCE: um port da aritmética dele dá a TSI exata.
- Não foi testado com um ARD real de Sentinel-1: o FORCE não gera esses arquivos.

### 33f: GRD para RTC local — **só se pedida**

Calibração, ruído térmico, ruído de borda e correção de terreno a partir da GRD. É a maior e a mais arriscada, e a
RTC pronta do Planetary Computer cobre o uso. **Não começar sem pedido explícito.**

### Ordem

33a → 33b → 33c → 33d → 33e. As três primeiras já dão o fluxo completo.

## Fase 34: monitoramento contínuo, com o estado salvo entre uma imagem e a próxima (proposta de 2026-12-26)

Objetivo: treinar uma vez sobre o histórico, guardar o estado de cada pixel em disco e, a cada imagem nova,
atualizar só com ela e receber o mapa de alertas. Hoje cada imagem nova exige ler e reprocessar a série inteira.

**Escala é requisito, não etapa final** (pedido de 2026-12-26): o desenho tem de servir de uma área pequena a um bioma
inteiro, em muitos tiles e muitas máquinas. O que custaria caro mudar depois (o tamanho do estado, o formato em disco e a
divisão do trabalho) é decidido agora; o resto se otimiza medindo.

**Situação (2026-12-26):** 34a a 34e prontas; 34i com a função pronta; 34f pronta, menos a rede; falta a 34g. Os tamanhos e tempos
marcados como estimativa são contas feitas sobre o código e sobre os benchmarks que já existiam.

### O que já existe

- **`zeit.sccd`** já devolve o estado de quase tempo real: `nrt_mode`, `n_anomalies`, `anomaly_start`,
  `anomaly_statistic`, `anomaly_magnitude`, `last_statistic`, `last_observation`, `n_queue`. O filtro de Kalman que
  permitiria continuar (`struct Kalman` em `sccd.rs`) existe só na memória e é descartado no fim.
- **`zeit.ewmacd`** treina antes de `train_end` e monitora o resto com um modelo fixo.
- **`zeit.bfast_monitor`** monitora a partir de `monitor_start`, também com o modelo do histórico fixo.
- **`build_time_series`** (Landsat, Sentinel-2, HLS, Sentinel-1) já traz as imagens novas, e o `level2_series` já tem o
  padrão de gravação segura a copiar: pasta `.part`, `os.replace` e marcador JSON.
- **Lacuna no `extract_events`:** no CCDC e no S-CCD ele só conta a quebra que tem um modelo depois dela
  (`_ccdc_candidates`). Uma quebra recém-confirmada não vira evento, e é justamente a que interessa num alerta.

### O que se achou lendo o código

- **EWMACD: a persistência reescreve o passado recente.** Uma sequência de sinais mais curta que `persistence` recebe o
  sinal da última que durou; quando ela completa o mínimo, as datas dela voltam ao valor próprio, e o `break_time` é a
  **primeira** data da sequência. O estado precisa guardar a sequência pendente, não só o último valor da carta.
- **EWMACD: falta um número na saída.** O filtro das datas novas (`xbar_monitor`) usa `s0`, o desvio dos resíduos de
  todo o treino, e não o `sigma` que a função devolve. O `s0` tem de entrar no estado.
- **S-CCD: não é causal.** Duas contas usam a série inteira, inclusive o futuro:
  - o `adj_rmse` de cada banda é a mediana das diferenças entre observações vizinhas de **toda** a série; ele limita por
    baixo o RMSE do teste e entra no Tmask;
  - o corte de 25% de observações limpas (`T_CLR`) é decidido com a contagem final.

  Uma imagem nova pode, portanto, mudar uma decisão antiga. Isso não é erro do `sccd` em lote, mas impede que o modo
  contínuo dê os mesmos números sem um modo causal.
- **S-CCD: a fila não tem tamanho fixo.** Sem modelo (no começo ou depois de uma quebra), o pixel precisa das
  observações cruas até juntar 18 delas em pelo menos um ano, e a busca para trás vai até a última quebra.
- **BFAST Monitor não cabe num estado pequeno.** O MOSUM precisa de uma janela de resíduos, e a `magnitude` é a mediana
  dos resíduos de **todo** o monitoramento. Fica fora: ele já é rápido, e roda-se de novo.

### Quanto custa, e onde está o gargalo (estimativa, corrigida pela 34a)

**Corrigido em 2026-12-26:** as contas abaixo comparam só **bytes**, e a conclusão delas para o S-CCD estava errada. Medido
com o cálculo junto (34a), o estado do S-CCD compensa a partir de umas 6 datas, não de 280. O texto fica como estava.

**O estado, com tudo em `float64`:**
- **EWMACD:** ~20 números por pixel, ~160 bytes: 5 coeficientes, `s0`, `sigma`, a média móvel, a contagem, o último sinal
  sustentado, a sequência pendente com as datas e os eventos. Só ~104 bytes mudam a cada imagem.
- **S-CCD com 6 bandas:** ~1,8 KB por pixel. Por banda são 32 números (6 do estado, 21 da covariância simétrica, `h`, 3
  ruídos e a soma dos quadrados), mais o `adj_rmse` e a janela de `conse` observações. A fila não está na conta.

| | EWMACD, 160 B | EWMACD compacto, ~60 B | S-CCD, 1,8 KB |
|---|---|---|---|
| Tile HLS (3660 x 3660, 30 m) | 2,1 GB | 0,8 GB | 24 GB |
| Tile Sentinel-2 (10980 x 10980, 10 m) | 19 GB | 7 GB | 217 GB |
| Gran Chaco a 30 m (~1,1 milhão de km²) | 0,2 TB | 0,07 TB | 2,2 TB |
| Gran Chaco a 10 m | 1,8 TB | 0,66 TB | 20 TB |

**O cálculo é pouco.** Pelos benchmarks que existem, com 1 thread: o EWMACD gasta 77 ns por pixel e data (~1 s por imagem
de um tile HLS) e o S-CCD 4,4 µs (~1 min), já com a inicialização dos modelos dentro.

**O gargalo é ler e gravar o estado.** Uma imagem HLS de 6 bandas e QA tem ~0,17 GB sem compressão; o estado ingênuo do
S-CCD são 24 GB lidos e 24 GB gravados para incorporá-la. No mesmo disco, isso equivale a reler o histórico de umas **280
datas**; no EWMACD, umas 50. Ou seja: **a versão ingênua pode ser mais lenta que rodar tudo de novo.** O estado só compensa
se for pequeno, se só os blocos com dado novo forem tocados e se várias datas entrarem numa gravação só; ou quando o
histórico está na rede e o estado está perto.

### Regras da fase

- **Incremental igual ao de uma vez.** Para qualquer divisão das datas em atualizações, o resultado é, **bit a bit**, o do
  mesmo `Monitor` com a série inteira de uma vez. É o teste central; sem ele não há como confiar no estado salvo. Vale
  também com o estado compacto, porque ele é arredondado a cada observação nos dois caminhos.
- Com `precision="float64"`, o resultado é também o da função em lote, bit a bit. Com o compacto, a diferença é medida e
  publicada.
- **Escala:** a memória depende do tamanho do bloco e do número de threads, nunca da área; o custo de uma atualização
  depende dos blocos com dado novo, não do tile; nenhum tile depende de outro.
- Nenhuma otimização entra sem número antes e depois, e sem o teste de igualdade passar.
- Os padrões e os resultados do `sccd` e do `ewmacd` atuais não mudam.
- Uma falha no meio nunca corrompe o estado: o anterior continua válido até o novo estar completo.
- O motor fica no `zeit-core`, em Rust, para o Janus poder usá-lo. O disco e as datas ficam no Python.
- Cenas reais só de fontes gratuitas. No máximo 8 threads.
- Cada etapa termina com testes, documentação, a nota do que foi feito aqui e um commit. Push, tag e versão, só a pedido.

### A API proposta

```python
# uma vez: treina no histórico e grava o estado
mon = zeit.monitor(ndvi, method="ewmacd", train_end=2026)
mon.save("estado/20LKP")

# a cada rodada
mon = zeit.open_monitor("estado/20LKP")
novas = zeit.build_time_series(..., start_date=mon.last_date)
alertas = mon.update(novas)                  # Dataset; o estado novo já está gravado
zeit.save_raster(alertas, "alertas_2026-12-26")
```

- `zeit.monitor(cube, *, method="ewmacd" | "sccd", **parâmetros do método)` devolve um `Monitor`. Os parâmetros são os da
  função em lote, com os mesmos nomes e padrões.
- `Monitor.update(cube)` recebe uma ou várias datas. Aberto do disco, trabalha bloco a bloco e grava a geração nova no
  fim; criado em memória, fica em memória até o `save`.
- `Monitor.alerts` (os alertas atuais, sem imagem nova), `.last_date`, `.dates`, `.params`, `.method`.
- `zeit.open_monitor(path, *, at=None)`: `at="2026-10-01"` abre a última geração guardada até aquela data.
- Um pixel só (`pd.Series` ou `DataFrame`) também funciona, em memória, como nas outras funções.

**O mapa de alertas**, igual para os dois métodos:

- `alert`: 0 nada, 1 provisório, 2 confirmado, 3 recuperado (só o EWMACD distingue o 3);
- `alert_date`: a primeira observação que mostra a mudança; `confirm_date`: a que a confirmou. A diferença entre as duas
  é o atraso da confirmação;
- `new`: confirmado nesta atualização, o que uma rotina semanal quer listar;
- `n_anomalies`, `magnitude` (por banda no S-CCD), `direction` (perda ou ganho);
- `last_observation`: a última observação limpa. Sem ela, "nada" e "nublado há três meses" parecem iguais no mapa.

Um alerta confirmado fica no mapa com a data dele até haver outro; quem quer só os recentes filtra por data.

### Desempenho e escala: as decisões

**1. Estado compacto por padrão.** `float32` para os números, `uint16` para as datas (dias desde uma época), `uint8` para
contagens e sinais. O EWMACD cai para ~60 bytes por pixel, uns 33 deles alterados a cada imagem. `precision="float64"`
fica para conferir.

**2. Só os pixels que interessam.** `mask=` (floresta, por exemplo) no `zeit.monitor`: fora dela não há estado, cálculo nem
leitura. Bloco sem nenhum pixel na máscara não existe em disco.

**3. Só os blocos com dado novo.** A atualização lê primeiro a banda de QA. Bloco sem observação limpa não tem as outras
bandas lidas, nem o estado lido ou gravado. Para isso, uma data nublada não pode alterar o estado:
- no EWMACD, a data que falta só repete o sinal anterior; o caso da primeira data de monitoramento sai do cabeçalho;
- no S-CCD, a contagem dos 25% só importa enquanto o pixel não tem modelo, e fica junto da fila.

**4. Várias datas, uma gravação.** `update` recebe quantas datas houver, e cada bloco é lido e gravado uma vez só.

**5. Diário para o S-CCD.** *(Dispensado pela 34a, salvo em disco lento.)*
Uma imagem nova custa ~13 bytes por pixel, e o estado, centenas. O bloco acumula as observações
novas num diário pequeno e só a cada `consolidate=` datas o filtro as incorpora. Entre uma consolidação e outra, os alertas
**provisórios** saem dos coeficientes e do RMSE, sem ler as covariâncias. A quebra confirmada sai na consolidação, com o
resultado exato. Entra na 34e, se a 34a mostrar que compensa.

**6. O núcleo em Rust por bloco, não por pixel.** O estado em colunas (uma matriz por variável), para o compilador
vetorizar; os harmônicos calculados uma vez por data; nenhuma alocação por pixel. Sem FMA nem instruções que mudem o
resultado entre máquinas. Intrínsecos à mão, só se o perfil mostrar que o cálculo pesa.

**7. Leitura, cálculo e gravação ao mesmo tempo,** com uma fila curta entre eles, para o disco e a rede não esperarem o
processador. Um pool de threads só, com o total respeitando `n_jobs`: a 20b mediu que dividir threads por bloco piora.

**8. Blocos alinhados aos dos COGs** de entrada, para não descompactar o mesmo pedaço duas vezes.

**9. Um tile, uma pasta, uma tarefa.** Não há trava nem índice global. A divisão entre máquinas é a que já existe:
`run_tiles`, os ajudantes na rede local, `--shard` e o `zeit slurm`.

**10. Pronto para armazenamento em nuvem.** Arquivos que nunca são alterados e um ponteiro trocado no fim funcionam em disco
e em S3 ou GCS, onde não há rename atômico. A primeira versão só grava em disco, mas o formato não impede o resto.

**GPU fica fora:** com ~1 s de cálculo por imagem no EWMACD, ela esperaria pelo disco.

### O estado em disco

```
estado/20LKP/
  current.json                 aponta para o manifesto que vale
  manifest-000042.json         método, parâmetros, grade, bandas, datas usadas, formato e a versão de cada bloco
  manifest-000041.json         a geração anterior
  model/r03_c05.arrow          o que não muda depois do treino (só no EWMACD)
  state/r03_c05-000042.arrow   bloco tocado pela última atualização
  state/r03_c06-000039.arrow   bloco sem dado novo desde a 39: as duas gerações usam este mesmo arquivo
```

- **Um arquivo por bloco** (512 x 512 para começar), nunca alterado depois de gravado. São 64 blocos num tile HLS e 484 num
  Sentinel-2 a 10 m.
- **Uma geração é um manifesto.** Só os blocos tocados são gravados; os outros são compartilhados. Guardar mais gerações
  fica barato, e a atualização não copia o tile inteiro.
- **Atômico:** gravam-se os blocos, depois o manifesto e, por último, troca-se o `current.json` com `os.replace`. Uma queda
  antes disso deixa a geração anterior valendo; os arquivos órfãos são apagados na próxima.
- **Formato: Arrow com zstd ou lz4, a confirmar na 34a contra o Zarr.** O `pyarrow` já é dependência. Uma coluna por
  variável e uma linha por pixel da máscara; colunas de lista guardam a fila do S-CCD sem tamanho fixo, e só as colunas
  pedidas são lidas. O Zarr regrava o chunk no lugar, o que atrapalha a gravação atômica e as gerações.
- **Soma de verificação** por bloco no manifesto: um arquivo truncado é detectado, não lido.
- **Gerações:** as últimas `keep=2`, com limpeza do que nenhum manifesto usa. O espaço livre é conferido antes.
- **Trava por tile** contra duas atualizações ao mesmo tempo na mesma pasta.
- **`format_version`:** um estado de um formato desconhecido dá um erro claro, nunca é lido pela metade.
- **Conferência na atualização:** grade (CRS, transform, tamanho), nomes e ordem das bandas, escala, máscara e
  harmonização iguais às do treino. Diferente, é erro: uma troca de máscara ou de calibração parece mudança na floresta.

### As datas

- **Data já usada:** ignorada, com a contagem no log. Assim, rodar duas vezes a mesma rotina não muda nada.
- **Imagem atrasada** (mais antiga que a última usada): erro por padrão, com a lista das datas. `late="skip"` a descarta
  com um aviso. Para incluí-la, abre-se uma geração anterior com `at=` e atualiza-se de novo a partir dali.
- **Quanto a imagem demora** (medido em 2026-12-26, 30 dias sobre o Chaco, da passagem à publicação; mediana e percentil 90):
  HLS na NASA 35 h e 83 h, e o Planetary Computer publica junto (36 h); Sentinel-2 L2A 4 a 5 h e 6 h no Copernicus e no Earth
  Search, 36 h no Planetary Computer; Sentinel-1 GRD 2 a 3 h e 8 a 9 h; Landsat L2 30 h e 156 h na USGS, 139 h e 379 h no
  Planetary Computer. O pior caso do HLS passou de 10 dias.
- **Por isso, a imagem atrasada é rotina, não exceção:** a cena de um dia pode sair depois da do dia seguinte. O tutorial tem
  de mostrar a folga (só usar datas de mais de ~4 dias) e um `keep` maior com `at=`. A medir na 34g: quantas cenas se perdem
  com cada folga, e quanto isso atrasa a confirmação.
- **Cena reprocessada:** o estado não desfaz uma observação. O caminho é o mesmo do `at=`; se não houver geração
  guardada, treina-se de novo. O tutorial deve dizer para esperar o produto definitivo quando o provisório é trocado depois.
- **Cenas da mesma passagem** têm de ser juntadas antes (`merge_granules`), ou contam como duas observações na
  persistência e no `conse`.

### Etapas

**34a: medir, e fechar o formato** — **Feito** (2026-12-26)

- Protótipo fora do pacote, em dois tiles HLS do Gran Chaco (um no seco, um no úmido) com fonte gratuita, com estados
  falsos do tamanho certo.
- **O que se mede:** o tempo e os bytes lidos e gravados por imagem, para refazer tudo (histórico na rede e em disco local)
  e para atualizar o estado, ingênuo e compacto; a fração de blocos sem dado novo por imagem, que diz quanto a decisão 3
  poupa; Arrow contra Zarr; zstd, lz4 e sem compressão; blocos de 256, 512 e 1024.
- **Para o S-CCD:** o diário com consolidação a cada 1, 4, 8 e 16 datas.
- **Meta, a rever com os números:** no EWMACD, atualizar um tile com uma imagem custa no máximo o dobro de só ler essa
  imagem. No S-CCD, menos que refazer um histórico de 100 datas em disco local.
- **Aceite:** os números anotados aqui e o formato, o tamanho do bloco e a precisão escolhidos por eles. E a decisão: seguir,
  ou seguir só com o EWMACD.

**O que se mediu** (i5-13600K, 8 threads, NVMe de 5 a 6 GB/s sem cache). Dois tiles HLS do Planetary Computer, `T20KQA` (Chaco
seco) e `T21JUM` (úmido), de 2025-09 a 2026-12: 305 cenas, vermelho, NIR e Fmask, 13,2 GB baixados a 29 MB/s. Os tempos são por
pixel, em 1024 linhas de cada tile, com NDVI, estado real do motor da 34b treinado em 12 meses, e arquivos no cache do sistema.

- **Blocos sem nenhum pixel limpo, por data** (seco e úmido): 39% e 39% com 256; 36% e 34% com 512; 30% e 26% com 1024. Só ~15%
  das datas têm menos de 1% de pixels limpos.
- **O estado do EWMACD comprime muito:** a parte que muda, de 46 bytes para 10 (lz4) ou 6,7 (zstd). O modelo quase não: 28 e 25.
- **Formatos** (bloco de 512, ns por pixel para gravar e ler a parte que muda; seco e úmido parecidos):

  | | bytes | gravar | ler |
  |---|---|---|---|
  | Arrow sem compressão | 46 | 7 | 19 |
  | Arrow lz4 | 10 | 31 | 28 |
  | Arrow zstd | 6,7 | 74 | 52 |
  | Parquet zstd | 7,0 | 34 | 113 |
  | Zarr zstd | 6,6 | 250 | 136 |

- **EWMACD, uma imagem nova:** ler o estado e o modelo, calcular e gravar custa ~110 ns por pixel, ~1,5 s num tile inteiro e
  ~1 s sem os blocos intocados. Refazer os 16 meses custa ~5,7 µs: **umas 50 vezes mais**, e cresce com o histórico.
- **A meta** (no máximo o dobro de só ler a imagem) vale com a imagem vindo da rede (~110 ns a 29 MB/s) e **não vale** com ela
  já em cache (11 ns). Em segundos é pouco, então não se persegue mais.
- **S-CCD:** refazer custa 285 ns por pixel e data (Landsat de Rondônia, 125 datas). Um estado de 900 bytes (`float32`, números
  aleatórios, o pior caso para comprimir) custa ~1,2 µs para ler e gravar, mais ~0,3 µs de disco. Atualizar com uma imagem dá
  ~1,8 µs contra ~31 µs de refazer 100 datas: **umas 17 vezes menos**.
- **Tamanhos reais para o Chaco a 30 m:** estado e modelo do EWMACD, ~46 GB. Imagens comprimidas, 3,2 bytes por pixel e cena:
  ~2,3 TB para 5 anos e ~9 GB por semana, com as 3 bandas.

**O que ficou decidido:**
- **Arrow com lz4**, com zstd como opção (disco lento ou rede), em blocos de **512**, alinhados aos de 256 dos COGs do HLS. Com 256
  seriam 225 arquivos por tile em vez de 64, para poupar 3 a 5 pontos a mais de blocos.
- **`float32` por padrão** no EWMACD. No S-CCD, só depois da comparação da 34e.
- **Segue também com o S-CCD.** O diário fica fora da primeira versão da 34e: só faria falta em disco lento.

**O que não se mediu:** disco comum e rede local; um estado real do S-CCD (não existe ainda); a variação entre rodadas, que nas
leituras do modelo sem compressão ou com lz4 foi grande (15 a 120 ns).

**34b: o motor do EWMACD com estado** (`ewmacd.rs`) — **Feito** (2026-12-26)

- Separar `ewmacd()` em treino (passos 1 e 2) e carta (passos 3 a 6), com um `State` por pixel e um `step` por
  observação. A função em lote passa a ser treino mais uma sequência de `step`, para haver um código só.
- O estado guarda a sequência pendente: até `persistence - 1` sinais e as datas deles.
- O núcleo trabalha num bloco de pixels por data, com o estado em colunas, `float32` ou `float64`.
- **Casos de borda a testar:** o treino que termina antes de `train_end`, sem nenhuma data de monitoramento; a primeira
  data de monitoramento nublada, que herda o sinal do treino; o pixel sem modelo; `persistence=1`; `rounding=False`.
- **Aceite:** os testes atuais do `ewmacd` passam sem mudança, e centenas de séries sintéticas com lacunas, cortadas em
  posições aleatórias, dão os mesmos bits que em lote (`float64`) e que de uma vez (`float32`). Os sinais do compacto contra os
  do `float64`, medidos no dado real. A velocidade em lote não piora, e a do `step` por pixel e data entra no
  `benchmarks/bench_core.py`.

**O que foi feito:**
- `zeit-core/src/ewmacd/monitor.rs` (`start`, `update`, `events`) e `_core.ewmacd.monitor_start`, `monitor_update` e
  `monitor_events`. O estado são colunas do numpy, prontas para o Arrow.
- **Fuga do plano:** o lote não virou "treino mais uma sequência de `step`". Os dois dividem o treino e o passo da carta; a
  persistência do lote continua sobre a série inteira, e o incremental tem uma máquina de estados própria. Os testes provam
  que as duas concordam.
- Uma data fora da carta não muda nenhum byte do estado. O sinal que ela repete só importa na primeira data de
  monitoramento, e esse caso é resolvido depois, na data seguinte ou na leitura dos eventos.
- **Tamanho** (`persistence=3`, 2 harmônicos): 74 bytes por pixel em `float32` (28 fixos e 46 que mudam) e 126 em `float64`,
  contra os ~60 e ~160 estimados acima.
- **Contra o lote:** séries sintéticas em 13 combinações de parâmetros, data a data, e qualquer divisão das datas dá os
  mesmos bytes. Em dado real (Landsat de Rondônia, 160 mil pixels, NDVI e NBR, 3 combinações de parâmetros, 81 datas uma a
  uma): **0 divergências em 77,8 milhões de comparações**. O `ewmacd` em lote tem os mesmos bits da 3.16.0.
- **`float32` contra `float64`**, no mesmo dado real: 2 diferenças em 77,8 milhões, nenhuma na última data.
- **Velocidade** (i5-13600K, por pixel e data, com a cópia do estado): uma data, 56 ns com 1 thread e 13 ns com 8; trinta datas
  de uma vez, 27 e 4 ns. O lote ficou igual ou um pouco mais rápido (138 → 135 ms no benchmark).
- **Depois, para os alertas:** o estado guarda também a perda **mais recente** (o lote só dá a primeira) e a saída, a sequência
  de perda ainda provisória. São mais 10 bytes por pixel sem compressão (84 com o modelo) e ~5 ns por pixel com 8 threads.
  Conferida contra os sinais do lote, data a data, em dois recortes do Chaco: 0 divergências.
- **Fica para a 34c:** guardar a lista de datas usadas (o motor não reconhece a repetição de uma data toda nublada), gravar e
  conferir os parâmetros (o estado não os carrega) e evitar a cópia do estado, que pesa quando entra uma data só.

**34c: `zeit.monitor`, o disco e os alertas** (`zeit/_monitor.py`, só com o EWMACD) — **Feito** (2026-12-26)

- `Monitor`, `open_monitor`, o formato em disco, as regras das datas e o mapa de alertas descritos acima.
- `extract_events` aceita o mapa de alertas, para comparar com os outros algoritmos no `agreement`.
- **Aceite:** o cubo dask dá os mesmos bits que em memória; um processo morto no meio da gravação deixa a geração
  anterior legível (testado de verdade, em mais de um ponto); repetir a atualização não muda nada; grade, bandas ou
  máscara diferentes dão erro; um bloco sem dado novo não é lido nem gravado (contado no teste); o pico de memória é o
  mesmo num tile e em quatro vezes a área dele.

**O que foi feito** (2026-12-26): `zeit.monitor`, `open_monitor` e `Monitor` em memória e em disco, `extract_events`, a CLI
(`zeit monitor start`, `update` e `status`) a API e o tutorial.
- **Em dado real** (dois tiles do Chaco, 1536 × 1536, 14 datas uma a uma, a pasta reaberta a cada uma, 3 processos mortos no meio
  de cada): igual ao cálculo de uma vez em memória e sem diferença do `zeit.ewmacd`; ~0,3 s por atualização com a leitura.
- **Fuga do plano:** a grade é um `.npz`, os blocos do modelo também levam o número da geração, e os alertas de um monitor em
  disco são lazy (dask).
- **Achado: o `xbar_monitor=20` esconde cortes rasos.** Ele descarta como nuvem toda observação a mais de 20 desvios do modelo, e
  o corte de uma mata estável passa disso. Medido com um corte simulado (NDVI a 0,25) sobre as séries reais, treino de só 4
  meses (o ruído pode estar subestimado):

  | | `xbar_monitor=20` | 40 | sem filtro |
  |---|---|---|---|
  | cortes confirmados, seco / úmido | 76% / 55% | 100% / 88% | 100% / 97% |
  | alerta falso com uma nuvem não mascarada, úmido (6% sem ela) | 16% | 38% | 50% |

  Nenhum valor resolve os dois.
- **Resolvido com `xbar_sustained`** (aprovado pelo usuário em 2026-12-26): a anomalia grande espera fora da carta, já como alerta
  provisório, e entra quando `persistence` observações válidas seguidas passam do limite do mesmo lado; a isolada é descartada.
  Ligada por padrão no `zeit.monitor`; desligada no `zeit.ewmacd`, que dá os mesmos bits de antes. É um acréscimo do Zeit, fora do
  script de Brooks e do Earth Engine. Custa 14 bytes por pixel sem compressão (98 com o modelo) e ~3 ns por pixel e data.

  | nos pixels verdes e estáveis, seco / úmido | filtro de 20 | com a regra | sem filtro |
  |---|---|---|---|
  | cortes simulados confirmados | 76% / 57% | 99,8% / 96,5% | 100% / 98% |
  | com alerta desde outubro, sem nuvem acrescentada | 92% / 6% | 92% / 6% | 92% / 6% |
  | com uma nuvem não mascarada | 95% / 16% | 95% / 16% | 97% / 50% |
  | com duas | 92% / 28% | 92% / 28% | 99% / 81% |

  O corte é confirmado na 3a observação limpa (mediana), como as outras perdas. Os 92% do seco são o treino de 4 meses: a floresta
  perdeu as folhas num período que o modelo não viu. O tutorial precisa de anos de treino.

- **Imagens do mesmo dia** (Landsat e Sentinel-2 no HLS) contam como uma observação, a média das limpas.
- **Cena real do tutorial:** Chaco seco do Paraguai (Boquerón), janela HLS de 12 km, um bloco de ~500 ha derrubado em faixas de
  abril a setembro de 2026. Treino de 2023 a 2025, 2026 data por data; floresta do WorldCover 2021. O bloco vem do próprio NDVI:
  não é validação independente.

  | | bloco confirmado | resto da floresta, no fim | resto, em algum momento |
  |---|---|---|---|
  | padrão | 100% | 1,4% | 24,6% |
  | `sigmas=4` | 100% | 0,9% | 11,9% |
  | `sigmas=4, persistence=5` | 99,8% | 0,8% | 8,2% |
  | `sigmas=5, persistence=5` | 99,2% | 0,5% | 4,3% |

  79% dos alertas passageiros começam de abril a setembro (58% em abril): a floresta perde folhas em datas diferentes a cada ano.
  É a linha de base da 34i, que tem de baixar a última coluna sem perder o bloco nem atrasar a confirmação.
- **Consertado no caminho:** `build_time_series` com L30 e S30 dava erro quando só um deles não tinha imagem no período.
- **Fica para a 34g:** a validação com amostra interpretada e o OPERA DIST-ALERT como comparação. O mkdocs não está instalado aqui,
  então o build estrito do site não foi rodado.

**34d: o S-CCD causal** (`zeit.sccd(..., causal=False)`)

- Com `causal=True`, cada decisão usa só o que havia até a última observação da janela examinada: o corte dos 25% e o
  `adj_rmse` são calculados quando o modelo inicia, e o `adj_rmse` fica congelado enquanto ele durar.
- **A decidir medindo:** depois de uma quebra, o `adj_rmse` vem só da fila nova ou continua o do primeiro modelo.
- Serve também sozinho: rodado no histórico, mostra que alertas teriam saído em cada data e com que atraso, que é como se
  escolhem `conse` e `prob_threshold` para uma região.
- **Aceite:** os números de Rondônia nos três casos (lote atual, causal, pyxccd): pixels com o mesmo número de quebras e
  quebras a até uma observação. Hoje o lote tem 85% e 75% contra o pyxccd. Se o causal ficar bem pior, parar e discutir.
  Rondônia fica aqui porque é onde a comparação com o pyxccd já existe; repetir num tile do Chaco.
- **FEITA (2026-12-26).** O lote dá os mesmos bits de antes. Um teste corta a série em muitas datas: nenhuma quebra confirmada
  muda no causal (no lote, sim). Rondônia, 4096 pixels (57 observações limpas cada):

  | | lote | causal, fila nova | causal, 1o modelo | causal, sem congelar |
  |---|---|---|---|---|
  | mesmo número de quebras que o pyxccd | 85,1% | 84,5% | 84,5% | 84,6% |
  | quebras do pyxccd a até uma observação | 76,4% | 67,7% | 67,6% | 69,3% |
  | cortes simulados de 50% achados, Rondônia | 90,9% | 88,9% | 88,9% | 89,8% |
  | idem, Chaco úmido / seco | 47 / 58% | 43 / 53% | 41 / 53% | 42 / 53% |

  A diferença vem toda do `adj_rmse`: com as ~24 primeiras observações ele sai 6 a 21% maior que com a série inteira (mediana), e o
  teste fica mais duro. O pyxccd também usa a série inteira, por isso concorda mais com o lote.
- **Decidido:** o `adj_rmse` vem da fila nova. Empata com os outros e o estado não guarda nada a mais.
- **Achado: os padrões do S-CCD não servem para séries densas.** No Chaco (~60 observações limpas por ano), 93 a 95% dos pixels de
  floresta têm quebra sem corte nenhum, no lote e no causal, e cada quebra falsa deixa o pixel um ano sem modelo. Causal, cortes de
  50% em 1500 pixels, úmido / seco:

  | `conse` | `prob_threshold` | falsas em 17 meses | cortes achados | confirmado em (dias) |
  |---|---|---|---|---|
  | 6 | 0,99 (padrão) | 65 / 78% | 43 / 52% | 32 / 30 |
  | 6 | 0,999999 | 11 / 10% | 77 / 64% | 31 / 30 |
  | 10 | 0,999999 | 4 / 5% | 86 / 61% | 55 / 62 |
  | 14 | 0,999999 | 2 / 4% | 84 / 59% | 80 / 100 |

  Os padrões do `sccd` ficam (são os do artigo); a tabela está no tutorial. A 34e precisa de padrões próprios no `zeit.monitor`.
  A janela de 80 dias do artigo equivale aqui a `conse` 14.

**34e: o S-CCD com estado** (`sccd.rs` e `method="sccd"`) — **Feito** (2026-12-26); aprovada pelo usuário com as medidas abaixo à vista

- Os dois métodos nos mesmos 2000 pixels de floresta do Chaco, corte simulado de 40% do pixel em 2025-06; falsos de 2025-01 a
  2026-05. S-CCD causal com 6 bandas, EWMACD com NDVI, normalizados na janela de 3 km:

  | úmido / seco | falsos | cortes achados | confirmado em (dias) |
  |---|---|---|---|
  | S-CCD, `conse` 6, p 0,999999 | 5,0 / 2,5% | 78 / 63% | 34 / 52 |
  | S-CCD normalizado, idem | 5,8 / 3,1% | 87 / 85% | 34 / 52 |
  | S-CCD normalizado, `conse` 10 | 5,0 / 2,1% | 94 / 78% | 55 / 78 |
  | EWMACD normalizado, `sigmas` 11 | 0,4 / 0,3% | 95 / 91% | 26 / 38 |

  O EWMACD normalizado ganha em tudo, com uma banda e ~40 bytes por pixel contra ~900. A favor do S-CCD: sem normalização ele
  resiste melhor a um ano seco como 2024 (10 a 11% de falsos, contra 88 a 99% do EWMACD com `sigmas` 3).
- "Achado" é, no S-CCD, uma quebra a até 3 observações do corte; no EWMACD, estar em alerta no fim. Corte simulado, não real.
- **Decidido pelo usuário:** o monitoramento só com o S-CCD, em **todos** os pixels, tem de existir (`method="sccd"`). Rodar o S-CCD
  só nos pixels alertados pelo EWMACD é uma **opção**, desligada por padrão.

- O estado: os filtros de Kalman, o `adj_rmse`, as contagens dos 25%, a janela de `conse` observações, o início do
  segmento, a última quebra e o número de quebras. Os segmentos encerrados saem no resultado da atualização.
- **A fila** fica fora do vetor de tamanho fixo: por bloco, uma lista compacta só dos pixels sem modelo. Um pixel que
  nunca estabiliza (lavoura, por exemplo) a faria crescer para sempre: um `max_queue` descarta as mais antigas, e essa é
  a única diferença permitida em relação ao lote causal, dita na documentação e contada nos `attrs`.
- `float32` cai para ~0,9 KB por pixel; é o padrão só se a medida mostrar quebras iguais ou quase. A covariância em
  `float32` pode deixar de ser positiva ao longo de anos: testar séries de 35 anos.
- As covariâncias ficam em colunas à parte, para o alerta provisório não as ler. Sem o diário na primeira versão (34a).
- **Referência a conferir:** o pyxccd parece ter uma atualização incremental própria (`sccd_update`). Se existir na versão
  usada, rodá-la em caixa-preta como o `sccd_detect`, sem ler o código.
- **Aceite:** igual, bit a bit, ao `sccd(causal=True)` da série inteira em qualquer divisão das datas, enquanto a fila
  não passar do `max_queue`.

- **O que foi feito:** o motor (`rust/zeit-core/src/sccd/monitor.rs`; o lote e o monitor usam o mesmo laço), `zeit.monitor(method="sccd")`
  em todos os pixels, na memória, em pasta, em muitos tiles e na CLI, e `zeit.confirm_alerts`, a conferência opcional só dos alertados.
  O `extract_events` lê os alertas do S-CCD (uma banda, ou o comprimento da mudança em todas).
- **Aceite conferido** em Rondônia e nas duas janelas do Chaco: qualquer divisão das datas dá os mesmos bytes; em `float64`, as
  quebras, os coeficientes e o RMSE são os do `sccd(causal=True)`, bit a bit; em `float32`, nenhum pixel com quebra diferente. Daí o
  `float32` por padrão. A série de 35 anos em `float32` **não foi testada**. A maior fila foi de 206 observações (`max_queue` 300).
- **Padrões do monitor:** `conse` 6, `prob_threshold` 0,999999, `outlier_prob` 0,9999999, os que deram melhor resultado na 34d.
- **Custo:** 2,6 µs por pixel e data com 1 thread, 0,74 µs com 8; por pixel em disco, 788 bytes de modelo, 31 de contagens e 106 de
  fila, por geração. No Chaco úmido real, 24.317 pixels e 141 atualizações: 0,14 s cada, e os mapas iguais aos de uma vez só.
- **A conferência ajuda a ordenar os alertas, não a apagá-los.** Cortes simulados de 40% em alerta no fim do ano / outros pixels
  de floresta em alerta, em séries HLS reais:

  | | úmido 2024 | úmido 2026 | seco 2024 | seco 2026 |
  |---|---|---|---|---|
  | EWMACD normalizado, `sigmas` 11 | 86 / 0,3% | 93 / 0,0% | 76 / 0,1% | 69 / 7,9% |
  | idem, confirmado pelo S-CCD | 57 / 0,0% | 88 / 0,0% | 43 / 0,0% | 65 / 7,5% |
  | EWMACD com NDVI, `sigmas` 3 | 100 / 0,9% | 100 / 0,1% | 82 / 1,6% | 75 / 8,2% |
  | idem, confirmado pelo S-CCD | 75 / 0,0% | 92 / 0,0% | 72 / 0,0% | 58 / 7,6% |
  | S-CCD em todos os pixels | 76 / 6,6% | 93 / 0,4% | 77 / 1,9% | 73 / 8,3% |

  No seco de 2026, uns 8% dos outros são o corte real do tutorial. Parte do que se perde é "não sei" (`agreement` 3): o S-CCD não
  tinha modelo na data do alerta, de 1 a 29% dos cortes conforme o caso.
- O `sccd_update` do pyxccd **não foi conferido**.

**34f: muitos tiles** — **Feito** (2026-12-26), menos a medida com 2 máquinas

- **Desenho decidido (2026-12-26): não passa pelo `run_tiles`.** Ele marca cada tile como terminado, e um monitor nunca termina.
  O estado já sabe as datas que usou e ignora as repetidas, então é ele o registro: rodar de novo retoma e põe em dia. Uma camada
  fina (`zeit monitor start | update --tiles`) percorre os tiles e reaproveita do `run_tiles` só a divisão (`--shard`, arrays do
  Slurm). Várias máquinas, por um disco comum, cada uma com a sua parte; a trava da pasta impede dois processos no mesmo tile.
- Um tile que falha não segura os outros, e a próxima rodada o põe em dia com as datas que faltaram.
- `zeit monitor status pasta/`: por tile, a última data, as falhas, o tamanho em disco e os atrasados.
- Os alertas saem em um COG por tile, só com os blocos tocados preenchidos, e um VRT junta todos.
- **Aceite:** a vazão (pixels por segundo) medida com 1, 2, 4 e 8 threads numa máquina, e com 1 e 2 máquinas na rede local; o
  ponto em que o disco passa a limitar anotado. Dela sai a estimativa para o Chaco inteiro, dita como estimativa.

- **O que foi feito:** `zeit.start_monitors` e `zeit.update_monitors` (`zeit/_monitor_tiles.py`), `zeit monitor start | update --tiles`, e o
  `status` de uma pasta de monitores. A divisão do Slurm não fica gravada, ao contrário do `run_tiles`: um array menor deixaria
  tiles sem atualizar, sem aviso. Um array com lacunas é recusado.
- **A vazão medida** (uma máquina, disco local, arquivos já no cache do sistema; sintético, 80 datas de treino, 35% de nuvem, sem
  máscara; um tile de 2560 × 2560):

  | threads | treino | atualização de uma data |
  |---|---|---|
  | 1 | 0,23 Mpx/s | 4,6 Mpx/s |
  | 2 | 0,40 Mpx/s | 4,9 Mpx/s |
  | 4 | 0,70 Mpx/s | 6,4 a 7,0 Mpx/s |
  | 8 | 1,1 Mpx/s | 5,4 a 14 Mpx/s |

  - Os mapas de alerta e o mosaico somam ~1,4 s por tile desses (eram 2,7 s, antes de gravar os sete arquivos ao mesmo tempo).
  - Tile pequeno não escala: cada tarefa é um bloco de 512 × 512, e um tile de 1024 × 1024 tem só quatro.
  - O disco local não limitou o treino. Disco de rede e duas máquinas: **não medidos**.
- **Estimativa para o Chaco** (~1,1 milhão de km², ~1,2 bilhão de pixels a 30 m, sem máscara, 8 threads): 2 a 4 minutos por data, mais
  ~4 dos mapas; o treino, uns 20 minutos com 80 datas, mais com séries maiores; o estado, ~50 GB (40 bytes por pixel, duas
  gerações, no dado sintético). O download das imagens fica de fora, e é ele que deve dominar.

**34g: cena real, tutorial e CLI**

- **Área de teste: o Gran Chaco**, seco e úmido, a 30 m. Treino até uma data e depois as imagens uma a uma, como se
  chegassem hoje, comparadas com o lote e com uma amostra interpretada (`zeit` já tem a interpretação por ponto). Levantar
  antes que mapas de desmatamento da região servem de segunda referência.
- Anotar o atraso da confirmação, não só o acerto, e os falsos alertas num ano de seca e em áreas queimadas: a floresta
  seca perde folhas e varia muito de um ano para o outro, o pior caso para um modelo fixo como o do EWMACD.
- **A triagem em dois passos** (o EWMACD vigia tudo, o S-CCD confere só os alertados) ainda é uma hipótese. A medir, contra
  a mesma amostra interpretada:
  - quantos falsos alertas do EWMACD o S-CCD elimina, no total e separados por ano de seca, queimada e floresta que perde
    folhas;
  - quantas mudanças reais ele descarta por engano, e quantas o EWMACD já não tinha visto (essas o S-CCD não recupera);
  - o EWMACD mais sensível (`sigmas`, `lmbda`, `persistence`): até onde dá para alertar demais sem a conferência pesar;
  - o atraso: o S-CCD pede 6 observações limpas (`conse`), o EWMACD 3 (`persistence`);
  - o custo: a fração de pixels e de **blocos** alertados por rodada. Alertas espalhados obrigam a reler quase tudo;
  - as três opções lado a lado: só EWMACD, só S-CCD, e os dois.
- `docs/tutorials/monitoring.md`: do treino à rotina semanal, com o que fazer com uma imagem atrasada. Dizer que, para uma
  área pequena com o cubo em disco, rodar o `sccd` de novo é mais simples.
- CLI: `zeit monitor start`, `zeit monitor update` e `zeit monitor status`, para o agendador de cada um chamar.
- **Primeira comparação com mudanças reais** (2026-12-26), sem cortes simulados: floresta das duas janelas do Chaco, HLS desde 2021, contra
  o OPERA DIST-ANN (perda de vegetação, todos os tipos) e o Hansen v1.13, lidos no Earth Engine. "Floresta com perda" é a parte dela com
  uma perda confirmada em algum momento do ano; "achados" são os pixels do DIST com perda de 50% ou mais; "em um DIST", a parte dos
  alertas que cai num pixel do DIST ou do Hansen, de qualquer intensidade:

  | 2024, úmido / seco | floresta com perda | achados | em um DIST |
  |---|---|---|---|
  | EWMACD, NDVI, `sigmas` 3 | 86 / 93% | 96 / 99% | 3 / 3% |
  | EWMACD, NDVI, `sigmas` 8 | 31 / 23% | 92 / 95% | 8 / 6% |
  | EWMACD normalizado, `sigmas` 11 | 5,1 / 2,3% | 83 / 51% | 42 / 35% |
  | idem, confirmado pelo S-CCD | 1,3 / 0,6% | 47 / 37% | 79 / 95% |
  | S-CCD em todos | 6,6 / 2,1% | 54 / 54% | 20 / 46% |

  - Em 2024, ano de seca, o NDVI sem normalizar não serve: quase toda a floresta entra em alerta em algum momento.
  - Em 2025 houve pouca mudança (116 e 42 pixels do DIST com 50% ou mais). O normalizado achou 24% no úmido e 100% no seco; o S-CCD, 60 e 90%,
    mas no úmido alertou 4,9% da floresta, quase tudo em abril.
  - **As referências não concordam entre si**: no úmido em 2024, o DIST tem 1909 pixels de perda forte, o Hansen 107, e 28 são comuns. O DIST
    também usa o HLS. Nada disso é acerto nem erro medido: falta a amostra interpretada.
- **A amostra interpretada:** 100 pontos por janela para 2024, em cinco estratos (nenhum mapa, só o DIST, só o EWMACD, só o S-CCD, o DIST e um
  monitor), embaralhados e sem o estrato, para o `zeit.interpret`. Preparada, falta rotular.
- **Para 2026** (o corte real do tutorial), o DIST-ALERT só está nos servidores da NASA, com o login gratuito do Earthdata.
- `examples/`, o guia de escolha de algoritmo e o README.

**Teste da degradação** — **Feito** (2026-12-28). Cortes simulados de 10 a 40% do pixel (solo nu misturado na refletância em 1º de junho,
sem se recuperar) nas duas janelas do Chaco, com NDVI, NBR e NDFI (`zeit.unmix`), no `ewmacd` normalizado pela janela de 3 km. Médias de
2024, 2025 e 2026 nas duas janelas; "falsos" é a floresta sem corte com um alerta confirmado em algum momento do ano:

| `sigmas` / `persistence` | índice | falsos | 10% | 20% | 30% | 40% | dias até confirmar (20%) |
|---|---|---|---|---|---|---|---|
| 11 / 3 (padrão) | NDVI | 2,1% | 24% | 68% | 88% | 95% | 38 |
| 8 / 3 | NDVI | 6,2% | 44% | 83% | 95% | 99% | 29 |
| 8 / 10 | NDVI | 1,6% | 42% | 81% | 93% | 97% | 73 |
| 8 / 10 | NBR | 2,5% | 46% | 83% | 94% | 97% | 73 |
| 8 / 10 | NDFI | 2,0% | 37% | 74% | 90% | 96% | 78 |

- **Metade da hipótese se confirma:** o mesmo motor serve, com um limite mais baixo e mais persistência. O preço é o atraso, que dobra.
- **O NDFI não ajudou aqui:** acha menos cortes de 10 e 20% que o NDVI e o NBR. O teste mistura só solo; o NDFI foi feito para galhos e
  madeira seca (NPV) da exploração na Amazônia, que não foram simulados.
- Escolhida numa janela e testada na outra, a de 8 / 10 no NDVI achou 76 e 86% dos cortes de 20%, com 1,9 e 1,3% de falsos.
- O ano pesa: no úmido, em 2024 (seca), são 4,7% de falsos e 66% dos cortes de 20%.
- **Não testado:** a perda lenta ou que se recupera em meses (como a exploração seletiva), o S-CCD e cortes reais. A regeneração é outro
  problema, anual (`landtrendr`, `recovery_metrics`), e não um alerta.

**34h: alerta bayesiano com Sentinel-1 — só se pedida**

- Um método novo, na linha do RADD (Reiche et al.): a probabilidade de não floresta de cada passagem atualiza a do pixel,
  que passa de provisório a confirmado. O estado é pequeno, e o radar vê através das nuvens, o que vale muito na Amazônia.
- Usa a leitura e o filtro de speckle da Fase 33. O `quegan` usa outras datas para filtrar cada uma: para o modo contínuo
  é preciso o Lee, ou uma versão que só olhe para trás.
- Antes de começar: ler os artigos, ver a licença das implementações e definir a máscara de floresta e o treino das duas
  distribuições. Ótico e radar juntos no mesmo alerta seria um passo depois deste.
- **Medido antes de começar** (2026-12-28, pedido pelo usuário): o `zeit.monitor` de hoje serve para o Sentinel-1? Serve, com outras entradas
  e outro limite. Órbita única, treino de jul/2019 a 2020, imagens de 2021 a jun/2022 uma a uma, células de 50 m, Lee em cada data.
  Limites escolhidos nas duas áreas do tutorial; seis áreas novas de 5,5 km sorteadas na Amazônia. "Achado" é a perda de 2021 do Hansen
  confirmada em 2021; "falso", a floresta sem perda no Hansen nem alerta no RADD com um alerta confirmado em 18 meses:

  | média das 6 áreas novas | achado | falso |
  |---|---|---|
  | EWMACD, VH, `order=2, sigmas=3` | 80% | 31% |
  | EWMACD, VH, `order=1, sigmas=6` | 54% | 0,2% |
  | EWMACD, média de VH e VV em dB, menos a mediana da floresta na data, `order=1, sigmas=6` | 67% | 0,2% |
  | protótipo bayesiano, mesmas entradas, VH e VV somados | 69% | 0,3% |
  | RADD | 41% | 0 por definição (0,03% só contra o Hansen) |

  - A receita sai com funções que já existem e dá os mesmos números: `speckle_filter("lee")`, `coarsen`, `to_db`, média das bandas,
    `spatial_normalize(region=<imagem inteira>, percentile=50, mask=floresta)` e `monitor(order=1, sigmas=6, persistence=3)`.
  - **Quase todo o ganho vem das entradas, não do método.** O bayesiano confirma uns 12 dias antes (média das medianas por área).
  - **Varia muito com o lugar:** de 27 a 89% nas novas. Nas piores o VH do segundo semestre cai só 0,2 e 0,4 dB (mediana) de 2020 para 2021.
  - **Ressalvas:** o Hansen é de Landsat e só dá o ano, sem amostra interpretada; as configurações da tabela estão entre as primeiras nas
    áreas do tutorial, não são sempre a primeira; o protótipo segue a ideia do RADD, não é um porte; as seis áreas são de floresta úmida.
  - **No Chaco seco funciona melhor** (2026-12-28): quatro áreas sorteadas, a mesma receita sem ajuste, 2021 monitorado (a órbita acaba com o
    Sentinel-1B): 92% da perda do Hansen (84 a 100%) e 2,9% de falsos (0,1 a 8,5%). Com `sigmas=8`, 87% e 1,8%. O VH cai de 2 a 5 dB. Na área
    pior, 58% dos falsos encostam num corte de 2021 (o filtro e a célula borram a borda); sem essas células são 4,2%.
  - **O sinal some:** no Pará a queda é de 1,3 dB no trimestre do corte e de 0,4 dB um ano depois. No fim de 18 meses só 22% das células
    perdidas seguem confirmadas e 62% estão "recuperadas"; somar o `new` de cada atualização dá 95%.
  - **Decidido** (2026-12-28, usuário): fica a receita, sem método novo. Está em `docs/tutorials/monitoring.md`, com
    `tests/test_monitor_sentinel1.py` e `benchmarks/vs_references/s1_monitor.py`, onde está também o protótipo bayesiano. O método
    bayesiano segue só se pedido.
  - O pacote `bayts`, do autor do RADD, é CC BY 4.0. Os detalhes do artigo ainda não foram conferidos no texto original.

**34i: normalização espacial** (`zeit.spatial_normalize`, pedida em 2026-12-26)

- **A ideia** (Hamunyela et al. 2016; conferir os detalhes no artigo antes de escrever): uma seca atinge a floresta toda, e um
  desmatamento, só uma parte dela. Em cada data, o valor do pixel é comparado com o da floresta em volta, e a série dessa
  diferença perde boa parte da seca e da sazonalidade comuns. É o que mais falta a um modelo fixo como o do EWMACD.
- **Uma função geral**, para qualquer detector de um índice só (`ewmacd`, `bfast_monitor`, `landtrendr`...), não uma opção do
  monitor: `zeit.spatial_normalize(cube, *, window, percentile=95, mask=None, method="difference" | "ratio", min_valid=...)`.
  A referência é um percentil alto dos pixels limpos da máscara dentro da janela. Alto, para continuar sendo de floresta
  mesmo com parte da janela já desmatada.
- **Uma segunda forma, por região e tipo de floresta** (pedida em 2026-12-26): em cada data, a média e o desvio dos pixels
  limpos de cada classe da máscara (mata densa, arbustiva...) numa região de dezenas de km, e o pixel vira um z-score. É a
  ideia de Jaggy et al. (2026), que padronizam por tile de 35 km, com coníferas e folhosas separadas. Contra a janela por
  pixel: muito mais barata, aguenta desmates grandes e não mistura tipos de floresta; mas perde variações locais, como uma
  chuva isolada, e pode deixar degraus entre regiões e herdar os erros do mapa de tipos.
  - Na API, um `classes=` (mapa de tipos) e um `region=` no lugar do `window=`; a forma exata, ao escrever. O `classes=`
    serve também à janela.
  - Média e desvio são puxados pela área já desmatada: comparar com a mediana e o MAD.
- **O índice de perturbação** (DI, Healey et al. 2005): brilho menos verdor e umidade do tasseled cap, cada um padronizado
  pela floresta da região. Junta todas as bandas num número só, que é o que o EWMACD aceita. O `zeit.tasseled_cap` já dá os
  três componentes; a padronização é a do item acima, então não pede função nova, só um exemplo. O `"disturbance"` que ele
  também dá é o `TC-DI` do FORCE, **sem** a padronização: não é este índice. **O sinal é o contrário do
  NDVI:** a perda **aumenta** o DI, e o EWMACD a daria como ganho. Usar o DI com o sinal trocado.
- **Sem estado:** cada data é tratada sozinha, então o modo contínuo dá o mesmo que o lote sem nada a mais. A janela, o
  percentil e a máscara entram no manifesto, e uma atualização com outros é erro.
- **Não serve ao S-CCD como está:** a diferença sai do `valid_range` e da escala de reflectância que ele espera.
- **Motor em Rust:** percentil por janela deslizante com histograma, para o custo quase não crescer com a janela (3 km são
  ~100 pixels a 30 m). A precisão do histograma é documentada, ou o percentil é exato em inteiros.
- **Cuidados:**
  - desmate maior que a janela: a referência também cai, e o sinal some;
  - poucos vizinhos limpos: abaixo de `min_valid` a data é faltante, e não uma referência ruim;
  - floresta misturada (mata densa ao lado de arbustiva): a referência é sempre a mais verde, o que o modelo por pixel
    absorve enquanto a mistura não muda;
  - a janela pede uma margem de **imagem** em volta de cada bloco, nunca do estado dos vizinhos. Na borda do tile ela é
    truncada, e dois tiles sobrepostos podem diferir ali: medir quanto.
- **Aceite:** igual ao `numpy.nanpercentile` por força bruta, dentro da precisão documentada; por blocos, o mesmo que em
  memória; 1 e 8 threads, o mesmo; a velocidade anotada. Se houver implementação dos autores com licença que permita, a
  comparação com ela em caixa-preta.
- **O experimento que decide se ela vale:** `ewmacd` com e sem a normalização, em tiles do Chaco seco e do úmido, num ano de
  seca forte. Contar os falsos alertas, as mudanças perdidas (separando os desmates grandes) e o atraso, com janelas de 1, 3
  e 5 km e percentis 50, 90 e 95, e com a forma por região, com e sem os tipos de floresta. Em três índices: NDVI, NBR e o
  DI (este só na forma por região, que faz parte dele). Roda com o `ewmacd` em lote, sem esperar o `zeit.monitor`. O padrão
  sai desses números.

- **Feito (2026-12-26): a função** (`zeit/_spatial_normalize.py`, `rust/zeit-core/src/spatial_normalize.rs`), com `window=` ou `region=`
  em pixels, `classes=`, `method="difference" | "ratio" | "zscore"` e `min_valid=`. O percentil é exato em nós a cada `step`
  pixels (`window // 8`) e interpolado entre eles. Na cena real: igual ao `numpy.nanpercentile` nos nós, o cubo lazy com os
  mesmos bits do em memória, e a tabela abaixo repetida com a função no lugar do protótipo. 20 datas de 1024 × 1024 em 0,69 s
  com 8 threads (`step=1`: 4,4 s por data).
  - O monitor guarda os parâmetros da normalização (e um checksum da máscara e das classes) e recusa imagens com outros. O
    `save_raster` grava o registro no arquivo.
  - O z-score da região detectou menos que a mediana da região (cortes de 40% com `sigmas=15`: 60 / 90 / 38% contra 71 / 94 / 73%).

- **O experimento, primeira parte (2026-12-26): vale, com o limite recalibrado.** A cena do tutorial (Chaco seco do Paraguai, 12 km,
  HLS, NDVI), com 3 anos de treino e um de monitoramento: 2024 (floresta até 0,19 abaixo da mediana dos anos de treino), 2025 (até
  0,26 acima) e 2026 (até 0,11 abaixo). Cortes simulados em 1º de junho, de 100% e de 40% do pixel, espalhados. Na tabela, 2024 / 2025 /
  2026: alertas falsos em algum momento e cortes de 40% confirmados no fim do ano, em %.

  | | `sigmas` | falsos | cortes de 40% |
  |---|---|---|---|
  | sem normalizar | 2 | 99,7 / 0,9 / 47,6 | 99 / 62 / 98 |
  | sem normalizar | 3 (padrão) | 98,6 / 0,0 / 13,9 | não medido |
  | sem normalizar | 8 | 29,0 / 0,0 / 0,5 | 32 / 0 / 3 |
  | mediana da região | 11 | 0,3 / 2,3 / 1,1 | 88 / 98 / 94 |
  | mediana da região | 15 | 0,0 / 0,0 / 0,5 | 71 / 93 / 80 |
  | janela de 3 km, p95 | 11 | 1,8 / 0,1 / 2,6 | 97 / 99 / 96 |
  | janela de 3 km, p95 | 15 | 0,2 / 0,0 / 0,9 | 90 / 96 / 88 |

  - **Sem normalizar, nenhum limite serve aos três anos.** Com ela, um só serve. Os cortes totais saem quase todos (≥ 99%).
  - **O limite tem de subir junto.** O `sigmas` é em desvios do próprio pixel, e a normalização diminui esse desvio: com o
    mesmo `sigmas=4` ela dá *mais* falsos em 2025 e 2026. Comparar sempre com a mesma detecção, nunca com o mesmo `sigmas`.
  - **O bloco real de ~500 ha** não some na janela: com 15, 98,2% (3 km), 98,4% (1 km) e 99,9% (região), sem atraso relevante.
  - **Descartados:** exigir os dois monitores juntos (perde os cortes parciais); tirar a mediana dos desvios de cada pixel da sua
    sazonalidade, com ou sem um peso por pixel (igual ou pior que a mediana simples).
  - **Limites:** uma cena só, um índice, cortes simulados, e o `sigmas` escolhido nos mesmos dados. Faltam o Chaco úmido, o NBR, o
    DI e os tipos de floresta antes de recomendar um número.

- **O experimento, segunda parte (2026-12-26): o Chaco úmido repete o resultado.** Janela HLS de 12,7 km em lon −59,083, lat −25,331
  (98% de floresta), que não serviu para escolher o `sigmas`. Cortes de 40% simulados na reflectância, com solo nu. 2024 / 2025 / 2026:

  | | `sigmas` | falsos em algum momento, % | cortes de 40% no fim, % |
  |---|---|---|---|
  | NDVI, sem normalizar | 3 (padrão) | 87,8 / 5,8 / 1,7 | 100 / 100 / 100 |
  | NDVI, sem normalizar | 8 | 33,1 / 0,2 / 0,0 | 78 / 75 / 87 |
  | NDVI, janela de 3 km | 11 | 5,6 / 0,8 / 0,3 | 88 / 90 / 97 |
  | NDVI, região | 15 | 2,8 / 0,1 / 0,1 | 86 / 85 / 92 |
  | NBR, sem normalizar | 8 | 7,2 / 1,3 / 0,0 | 81 / 82 / 92 |
  | NBR, região | 15 | 4,5 / 0,1 / 0,3 | 85 / 83 / 89 |
  | DI, região | 15 | 3,2 / 0,2 / 0,5 | 91 / 94 / 93 |

  - O ganho é de novo no ano ruim (2024). No NBR ele é pequeno: sem normalizar, com 8, já fica perto.
  - O DI pela região dá a melhor detecção com falsos parecidos. Feito com `spatial_normalize(..., region=, method="zscore")` em cada
    componente do tasseled cap (coeficientes do Landsat 8 de Baig et al. 2014, usados também no Sentinel-2 do HLS).
  - **Falta:** os tipos de floresta (`classes=`) e um desmate real no úmido.
- **Terceira parte (2026-12-26): os três índices no Chaco seco**, com os cortes na reflectância. Falsos / cortes de 40%, em %, 2024 / 2025 / 2026:

  | com `sigmas=11` | falsos | cortes de 40% |
  |---|---|---|
  | NDVI, janela de 3 km | 1,8 / 0,1 / 2,8 | 98 / 99 / 97 |
  | NDVI, região | 0,3 / 2,0 / 0,7 | 95 / 99 / 96 |
  | NBR, janela de 3 km | 1,5 / 1,2 / 5,4 | 99 / 99 / 98 |
  | NBR, região | 0,3 / 3,1 / 0,7 | 95 / 99 / 96 |
  | DI, região | 0,0 / 5,1 / 0,3 | 84 / 99 / 90 |

  - O NBR sem normalizar também não tem um limite para os três anos: com 3, 77,6 / 0,8 / 52,3 de falsos; com 8, 64 / 22 / 58 de detecção.
  - O DI, o melhor no úmido, não é o melhor aqui. Nenhum índice ganha nas duas cenas; janela e região empatam.
- **Padrões decididos pelo usuário (2026-12-26): os que foram melhor nos testes.** `zeit.monitor` usa `sigmas=11` numa série normalizada
  (pelo registro nos atributos) e 3 nas outras; `zeit.spatial_normalize`, janela de 3 km. O `zeit.ewmacd` fica com os de Brooks.
  O `zeit.monitor` **não** normaliza sozinho: a normalização fica como função separada (também decisão do usuário).

- **Referência: Jaggy et al. (2026)**, *Towards a near real-time remote sensing monitoring system of forest canopy cover loss
  in Bavaria, Germany*, Forestry 99(2), cpag022, doi:10.1093/forestry/cpag022 (CC BY 4.0). A Baviera inteira a 10 m, com
  Sentinel-2 e Landsat em composições de 15 dias, o DI, um limiar de 3 desvios contra o histórico do pixel e 6 datas
  seguidas para confirmar. Acurácia global de 0,85 em 1.042 pontos, com ~26% de comissão e ~10% de omissão na classe de
  perda; o atraso da detecção não foi avaliado.
  - **Lido só em parte:** métodos e números vieram de um resumo automático da página. Conferir no original e no suplemento
    antes de implementar ou citar.
  - Não se copia o detector (limiar por data; o EWMACD acumula desvios pequenos) nem as composições de 15 dias (seis seguidas
    são uns três meses até confirmar). E é floresta temperada: os números não valem como expectativa para o Chaco.

### O que não entra

- BFAST Monitor, CCDC e LandTrendr com estado: precisam da série (ver acima) ou a reajustam por construção.
- Agendamento, e-mail, painel e servidor: o zeit devolve o mapa, e cada um usa o agendador que tem.
- Monitoramento dentro do Earth Engine.
- Desfazer uma observação já incorporada.

### Riscos

- **O ganho pode não compensar** com o cubo em disco local: respondido na 34a, compensa em NVMe, no EWMACD e no S-CCD. Em
  disco comum, falta medir.
- **O estado do S-CCD a 10 m é enorme.** Saídas, nesta ordem: máscara de floresta, `float32`, diário, 20 ou 30 m, menos
  bandas. Uma covariância comum a todas as bandas o reduziria muito mais, mas é outro algoritmo: só com a fidelidade medida.
- **Alternativa ao estado do S-CCD: o EWMACD vigia tudo e o S-CCD só confere.** O EWMACD, barato e com um índice só, roda em
  todos os pixels; o S-CCD em lote, com todas as bandas, roda do zero só nos alertados, sem estado salvo. Se a 34a for ruim
  para o S-CCD, este é o caminho, e a 34e não é feita. Dois limites: o que o EWMACD não vê, o S-CCD não recupera, então o
  EWMACD tem de ser ajustado para errar por excesso; e a conferência relê o histórico dos blocos com alerta.
- **Falsos alertas em floresta seca:** o modelo fixo não acompanha secas longas. A 34i é a resposta proposta; os números saem
  dela e da 34g.
- **Muitos arquivos pequenos** pesam em Lustre e NFS: o bloco maior ou vários blocos por arquivo, se aparecer.
- **O custo da confiança:** um estado errado erra em silêncio por meses. Daí a igualdade bit a bit como regra, e um
  `mon.verify(cube)` que refaz uma amostra de pixels em lote e compara, se couber na 34c.
- **Compatibilidade:** depois de publicado, o formato em disco vira contrato. Publicar a 34c como experimental.

### Ordem

34b → 34a → 34c → 34i → 34f (com o EWMACD) → 34d → 34e. A 34b vem primeiro porque serve qualquer que seja o resultado da 34a; a
34a decide o formato em disco, de que a 34c depende. A 34g acompanha: o tutorial e a CLI do EWMACD saem com a 34c, e os do
S-CCD com a 34e. A 34c já dá uma função completa para um índice só, e a 34f a leva a muitos tiles antes do S-CCD, que é o
mais caro. A 34d vale por si, mesmo que a 34e não venha.

## Fase 35: os alertas como eventos (pedido de 2026-12-28) — **Feito**

Objetivo: o mapa de alertas vira uma lista de polígonos que continua de uma atualização para a outra. Um evento tem número, área, primeira e
última data e crescimento. É o que se leva a campo, e tira do caminho os pixels soltos e as bordas dos cortes.

- **O que já existe:** `polygonize`, `mmu_sieve` e `extract_events` (um evento por pixel, sem vizinhança).
- **35a: juntar.** Pixels vizinhos (8 direções) com datas de alerta a até `days` dias viram um evento; área mínima (`min_area`, em ha).
- **35b: acompanhar.** A cada atualização, um evento novo que toca um aberto é o mesmo evento e o faz crescer; dois que se encontram viram um, e
  fica o número do mais antigo. O número nunca muda nem é reusado. Repetir uma atualização não muda nada.
- **35c: gravar.** Um GeoPackage por monitor, com a situação de cada evento. Usa o `new` de cada atualização, e não só o último mapa: no radar o
  alerta some depois de meses (34h).
- **35d: muitos tiles.** Um corte na divisa de dois tiles é um evento só. A decidir: juntar no fim, sobre os arquivos dos tiles.
- **Desenho final (2026-12-28), no lugar da 35b a 35d:** guarda-se só o registro das perdas confirmadas (pixel, data do alerta e da confirmação,
  em Parquet), e os eventos são calculados dele. O número vem do primeiro pixel confirmado, então não há contador nem estado, `days` e a área
  mínima podem mudar depois, e os registros de vários tiles juntos dão um evento só na divisa.
- **FEITA:** `zeit.AlertLog` e `zeit.alert_events` (`zeit/_alert_events.py`), testes, API e tutorial. Nos 12 cubos, uma imagem por vez e de 5 em 5 dão
  os mesmos eventos; as 73 de uma vez mudam o contorno em até 11%, porque só a última perda de cada pixel na atualização é registrada. Com 1 ha:
  Amazônia 71,8% / 0,00%, Chaco 91,3% / 2,32% (achado / falso). 1 milhão de perdas em ~20 mil eventos: 23 s, quase tudo nos polígonos.
- **Segunda parte** — **Feita** (2026-12-28): `AlertLog.rewind(data)`, para quem volta com `open_monitor(at=)`; `zeit monitor update --log` (com `--at`
  e `--tiles`), `update_monitors(log=)` e `zeit monitor events` (GeoPackage, GeoJSON, Shapefile, GeoParquet). A atualização anterior é registrada de
  novo antes da nova, o que recupera uma queda entre o estado e o registro. Os polígonos saem em lote: 1,07 milhão de perdas em 20 mil eventos, de
  16,2 para 2,5 s, com geometrias idênticas. Na `new4` real, voltar com `--at` deu o mesmo registro de uma linha que nunca voltou.
- **Limite:** uma queda entre o estado e o registro durante um `--at` deixa as perdas abandonadas; repetir o comando com `--at` resolve.
- **Aceite:** o mesmo resultado para qualquer divisão das datas em atualizações; nos 12 cubos de `s1_monitor.py`, quanto caem os falsos e o que se
  perde de corte real, por área mínima.

**Medido antes do código** (2026-12-28), protótipo sobre a receita do Sentinel-1, células de 50 m, médias por área; `days` é a maior diferença
entre as datas de dois vizinhos do mesmo evento:

| `days=120`, área mínima | Amazônia (8 áreas): achado / falso | Chaco seco (4): achado / falso | Chaco: falso fora de um evento com corte real |
|---|---|---|---|
| sem mínimo | 73,3 / 0,21% | 92,3 / 2,91% | 1,20% |
| 0,5 ha | 72,2 / 0,05% | 91,9 / 2,55% | 0,84% |
| 1 ha | 70,8 / 0,00% | 91,5 / 2,38% | 0,67% |
| 5 ha | 67,3 / 0,00% | 89,8 / 1,96% | 0,34% |

- Com 1 ha, quase nenhum falso sobra na Amazônia, e custa 2,5 pontos do que se acha. No Chaco, a maior parte do que sobra é borda de corte real.
- `days=24` parte os cortes em pedaços (o achado cai a 62,7% com 1 ha, na Amazônia). De 120 dias a nenhum limite, quase nada muda.
- **Ponto de partida:** `days=120` e 1 ha para o radar. No óptico, a medir.

## Fase 36: óptico e radar no mesmo alerta (pedido de 2026-12-28) — **Encerrada** na medição (36a), sem função nova; o tutorial diz qual sensor usar

Objetivo: um alerta só, com a evidência do HLS e do Sentinel-1 somada. O radar cobre os meses de nuvem; o óptico, os lugares em que o radar mal
vê o corte (27 e 41% na 34h).

- **36a: medir antes.** Baixar o HLS das áreas da 34h e comparar só radar, só óptico e os dois, com os mesmos falsos. Se a soma não ganhar do
  melhor dos dois em cada lugar, parar.
- **Como somar:** dois candidatos, com os resíduos de cada sensor em desvios do próprio pixel. O bayesiano, na linha de Reiche et al. (2015, 2018) e
  do Fusion Near Real-Time (Tang et al.), ou um CUSUM comum aos dois. O teste abaixo favorece começar pelo CUSUM.
- **Requisito do usuário (2026-12-28):** somar os dois sensores é opcional. O monitoramento só com óptico (e só com radar) continua disponível.
  Proposta: uma função à parte, e o `zeit.monitor` fica como está, com um cubo de um sensor só. Os dois sensores têm datas, grades e modelos
  próprios, e como opção do `monitor` vários parâmetros dele mudariam de sentido. A saída tem os mesmos mapas, para o `AlertLog` servir aos dois.
- **A decidir:** a grade (30 m do HLS ou 50 m do radar), o peso de cada sensor e o que fazer quando um diz corte e o outro não.
- Depende da 35 só para a saída.

**36a, medição** — **Feita** (2026-12-28), `benchmarks/vs_references/s1_hls_fusion.py`: **a fase para aqui, pela regra acima.** HLS de 2020 (treino) e
2021 nas 12 áreas, células de 50 m, um CUSUM por sensor. "Soma": um CUSUM com as datas dos dois. "Qualquer um": o primeiro que passa do seu
limite. Ajuste escolhido nas outras áreas da região, com até 1% de falsos nelas; achado / falso na área deixada de fora:

| | Amazônia (8 áreas) | Chaco seco (4 áreas) |
|---|---|---|
| Só radar | 75,9 / 0,38% | 71,3 / 2,25% |
| Só óptico (NDVI) | 87,0 / 1,07% | 78,9 / 1,51% |
| Soma, radar + NDVI | 91,0 / 1,32% | 82,3 / 2,20% |
| Qualquer um, radar ou NDVI | 90,1 / 1,22% | 79,0 / 2,43% |

- O ganho da média na Amazônia vem de uma área só, a `new5`, com 7 observações limpas em 2021: óptico 4%, soma 37%, e o radar sozinho 56%. Nas outras
  sete, óptico e soma empatam (98,7%). No Chaco a soma acha mais com mais falsos, e na `dry3` o radar sozinho ganha dela (76 contra 66%).
- A soma não adianta o alerta na Amazônia (dia médio 210 nos dois, com 365 para o que não foi achado); no Chaco, 10 dias.
- O que decide é o número de observações limpas: óptico onde há bastantes, radar onde faltam. Um limite para isso não dá para tirar de uma área só.
- **Limites da medição:** um ano de treino no óptico (o HLS do Planetary Computer começa em 2020), 12 áreas de 5 km, e a referência é a perda do
  Hansen, que é óptica e pode favorecer o óptico.

**Teste do CUSUM** (Page 1954) — **Feito** (2026-12-28), protótipo em `benchmarks/vs_references/s1_monitor.py`. Soma os desvios de perda que
passam de 1 desvio padrão e alerta quando a soma passa de 8. Limites dos dois métodos escolhidos nas duas áreas do tutorial, com falsos de até
0,3%; médias das áreas sorteadas. "20%" são cortes simulados de 20% da célula (a célula cortada inteira cai 6 dB):

| | Amazônia: achado / falso | Chaco seco: achado / falso | 20%, Amazônia / Chaco |
|---|---|---|---|
| EWMACD, a receita da 34h | 67 / 0,2% | 92 / 2,9% | 72 / 50% |
| EWMACD, com `lmbda`, `persistence` e `rounding` também ajustados | 69 / 0,1% | 93 / 2,6% | 70 / 47% |
| CUSUM | 73 / 0,2% | 94 / 2,7% | 91 / 63% |

- Ganha nas seis áreas da Amazônia e em duas das quatro do Chaco (nas outras duas, igual ou 1 ponto abaixo). Contra a receita, confirma uns 12
  dias antes; contra o EWMACD com `persistence=1`, no mesmo dia.
- **Decisão proposta:** não entra agora como mais um método do `zeit.monitor`. É candidato a motor da Fase 36, porque soma evidência de sensores
  diferentes sem mudar de forma. O risco dele é o viés do modelo, que também se soma; só foi testado em um ano de monitoramento.

## Fase 37: CUSUM como método do `zeit.monitor`, para o corte parcial (proposta de 2026-12-28) — **Feito**

**37a, vários anos de monitoramento** — **Medida** (2026-12-28). A dúvida era se o viés do modelo se acumula na soma. Ajustes fixos: a receita da 34h
e o CUSUM do teste anterior (`slack=1`, `limit=8`), com cada observação limitada a 6 desvios. Cortes simulados em 1º de março de um dos anos,
achados até o fim dele; falsos acumulados até o último ano:

| Sentinel-1 | cortes de 20% | cortes de 30% | falsos no 1º ano → no último | atraso (20%) |
|---|---|---|---|---|
| Amazônia (4 áreas, 2021 a 2024), EWMACD | 44% | 90% | 0,14 → 1,16% | 102 dias |
| Amazônia, CUSUM | 59% | 97% | 0,12 → 0,64% | 110 dias |
| Chaco seco (4 áreas, 2021 e 2025), EWMACD | 50% | 85% | 2,8 → 4,9% | 120 dias |
| Chaco seco, CUSUM | 54% | 87% | 2,3 → 4,0% | 132 dias |

- O viés não apareceu: os falsos do CUSUM não crescem mais que os do EWMACD, nem depois de três anos sem imagens e com outro satélite (Chaco, 2025).
- No corte raso real de 2021 os dois empatam (90 e 89% na Amazônia, 92 e 92% no Chaco).
- Ganho claro só na Amazônia. No Chaco, o EWMACD com `sigmas=8, lmbda=0.1` empata com o CUSUM de `limit=10` (46 / 3,1% e 45 / 3,1%).
- HLS (NDVI normalizado, treino 2021 a 2023, monitoramento 2024 a 2026, uma área seca e uma úmida): com o ajuste escolhido na seca, 76 / 2,1% contra
  76 / 2,5% (`sigmas=11, persistence=3`) nela, e 79 / 4,8% contra 80 / 8,9% na úmida. Escolhido na úmida, só troca falsos por achados na seca.
- Limites: cortes simulados e permanentes (o corte real no radar se apaga em meses), e poucas áreas. Scripts em `build/s1_monitor/cusum_years`.

**37b, `zeit.monitor(method="cusum")`** — **Feita** (2026-12-28), `zeit/_monitor_cusum.py`, em NumPy; o EWMACD continua o padrão.

- `slack` e `limit` são obrigatórios: o par do radar (1 e 8) daria uns 30% de falsos no NDVI em três anos, e o do NDVI (2 e 13) quase não acharia
  nada no radar. O erro sugere os dois pares.
- Além do protótipo: a perda acaba quando a soma volta a 0 (aberta, ela fica presa em `limit`), e outra pode ser alertada depois. Cada observação é
  limitada a 6 desvios para os dois lados. A soma usa o erro de predição, para um treino curto não dar confiança demais.
- Nos dados reais, igual ao protótipo nas dez áreas (falsos com até 0,02 ponto de diferença numa delas). Bloco de 512 x 512: treino 1,5 s, uma data
  0,03 s; 110 bytes por pixel com `order=2`.

## Fase 38: dados maiores que a memória, sem o usuário perceber (pedido de 2026-12-28) — **Feito**

**Pedido:** quem usa o Zeit não deve se preocupar com as tecnicalidades de ter um dado maior que a memória do computador ou servidor. Quem
tem conhecimento técnico deve poder configurar. Então: automático por padrão, com ajustes ao lado, como já é com as threads
(`zeit config threads`). Uma máquina só; o cubo dividido entre várias máquinas continua em Para depois.

```python
nbr = zeit.load_raster("nbr_1985_2024.tif")      # 135 GB numa máquina de 64: o Zeit percebe e lê por blocos
zeit.save_raster(zeit.landtrendr(nbr), "lt")     # calcula e grava bloco a bloco, dentro da memória livre
```

**Medido antes de começar** (2026-12-28, scripts em `build/dask_memory`):

- `chunks="auto"`, o caminho que a documentação indica para um arquivo maior que a memória, não protege: o rioxarray escolhe até 128 MB *por
  banda*, e as funções juntam as datas. 40 anos de Landsat (7800 x 7800, int16) viram **um bloco só**, o cubo inteiro (4,5 GB, 18 GB em float64);
  300 datas de um tile do Sentinel-2 (135 GB, float32), blocos de 35 GB.
- Pico do Mann-Kendall num cubo de 0,31 GB (2048 x 2048 x 40, int16, 2 threads): 3,6 GB em memória, **4,8 GB com `chunks="auto"`**, 1,0 GB com
  blocos de 512.
- `chunks=None`, o padrão, carrega tudo sem olhar a memória livre.
- Numa chamada simples com um cubo dask, 30 funções ficam lazy e 46 já leem pixels (`coded`, `twdtw`, `mnf`, `snic`, `extract_events`, `unmix`,
  `speckle_filter`...). A sonda não separa quem lê uma amostra de quem lê tudo, e não chegou a testar as que pedem outros argumentos.

### Etapas

- **38a, o tamanho dos blocos e o orçamento de memória.** Um módulo só (`zeit/_memory.py`): a memória livre (e o limite do contêiner ou do job), o
  orçamento, e o bloco que cabe nele com todas as datas e bandas, alinhado com os blocos do arquivo. `chunks="auto"` passa a usar isso, e o
  `save_raster` calcula ao mesmo tempo só os blocos que cabem. Ajustes: `ZEIT_MEMORY` > `zeit config memory 16GB` > automático; `chunks=` por
  chamada continua mandando no bloco. O `zeit doctor` mostra o orçamento e de onde veio.
  **Feita** (2026-12-28). `chunks="auto"` antes e depois, no bloco calculado: Landsat de 40 anos, de 4,5 GB (o cubo inteiro) para 0,04 GB; Sentinel-2
  de 300 datas, de 35 GB para 0,07 GB. Um cubo de 1,25 GB no disco (4096 x 4096 x 40, int16; 5 GB em float64), de arquivo a arquivo, com 8 threads e
  o cache do GDAL em 64 MB nos dois casos por blocos, com os mesmos bits nos três modos:

  | | em memória | `ZEIT_MEMORY=2GB` | `ZEIT_MEMORY=300MB` |
  | :--- | ---: | ---: | ---: |
  | Mann-Kendall | 14,0 GB, 40 s | 0,74 GB, 28 s | 0,31 GB, 30 s |
  | LandTrendr | 16,5 GB, 39 s | 0,74 GB, 30 s | 0,33 GB, 33 s |

  Fica por cima do orçamento o cache de blocos do GDAL (até 5% da memória da máquina), não alterado.
- **38b, automático por padrão.** `chunks=None` lê em memória o que cabe no orçamento (como hoje) e por blocos o que não cabe, no `load_raster` e em
  toda função que recebe um caminho. `chunks=False` obriga a carregar. Também: um cubo lazy do usuário com blocos ruins (um
  por data, com a imagem inteira) vira um bloco enorme no `rechunk` das datas; e, com o cubo em memória, o `_metrics_dataset` calcula com todos os
  processadores.
  **Feita** (2026-12-28). A decisão sai só dos cabeçalhos (série: 32 bytes por valor; um mapa ou uma data: 4 vezes os bytes carregados). Sem nenhum
  `chunks`, com `ZEIT_MEMORY=1GB`, o cubo da tabela acima fica em 0,7 GB no Mann-Kendall e no LandTrendr, com os mesmos bits; o que cabe não muda
  de tempo nem de pico. Numa pasta de 500 arquivos a decisão custa 0,5% da leitura, e 15% com `crs=`/`res=`, que abre o cabeçalho de todos.
  - Um cubo lazy do usuário com a imagem inteira em cada data tem os blocos cortados, mas o dask segura cada data até todos os seus pedaços serem
    usados: o pico ainda pode chegar perto do cubo inteiro. Fica para a 38c.
  - Se o usuário chamar `.compute()` no resultado, o dask usa todos os processadores; o que o Zeit calcula usa as threads do Zeit.
- **38c, as funções que leem tudo.** Separar as que leem amostra ou resumo das que carregam o cubo; por tiles com margem onde o resultado é o
  mesmo, e um erro claro, com o tamanho e a saída, onde a imagem inteira é mesmo necessária.
  **Feita** (2026-12-28). As funções principais por pixel já seguravam pouco (`coded` e `twdtw` inclusive: o `coded` lê tudo na chamada, mas segura 7%).
  - Passaram a blocos, com os mesmos bits: `apply_majority_filter` (de 19 vezes o mapa para 0,6), `buffer_mask`, `smooth_probs`, `edge_gradient`,
    `texture`, `aoa` e `lagged_correlation`. Percentis e médias do mapa inteiro saem de passadas por blocos (`zeit/_stream.py`).
  - Precisam da imagem inteira, e agora dizem antes quanto pedem e quanto há livre (`MemoryError`): `snic`, `fields` (indica o `fields_tiled`),
    `watershed`, `polygonize`, `mmu_sieve` (de 19 para 11 vezes), `apply_mmu_filter` (de 23 para 9), `eof`, `parts`, `fdr`, `emerging_hotspots`... O
    `emerging_hotspots` iria a faixas se o núcleo em Rust aceitasse a média e o desvio de fora.
  - Tempo só do cálculo, em memória e em blocos de 1024 (8 threads): maioria 0,76 e 0,47 s; `smooth_probs` 2,1 e 2,0; `edge_gradient` 0,42 e 0,70;
    `texture` 5,8 e 5,9. Dentro do bloco, `n_jobs` é o de sempre: com 1 thread por bloco todos dividiam o mesmo pool de uma thread (35 s na `texture`).
  - Do arquivo ao resultado gravado, no cubo da 38a: Mann-Kendall 30 s em memória e 22 s automático com 1 GB; LandTrendr 28 e 24 s.
  - Um cubo lazy do usuário com uma imagem inteira por data não tem solução do lado do Zeit (o recorte precisa ser parte da leitura): documentado.
- **38d, não calcular duas vezes.** Um resultado lazy usado em vários produtos (gravar, extrair eventos, plotar) é recalculado a cada uso: guardar em
  disco o que é caro, na pasta de cache, e limpar depois.
  **Feita** (2026-12-29), `zeit/_keep.py`: cada bloco de um resultado caro é gravado (`.npy`) na primeira vez que é calculado e lido dali depois; a
  pasta some quando ninguém usa mais o resultado, no fim do processo, ou, se ele foi morto, no próximo uso. `ZEIT_KEEP` > `zeit config keep` > a pasta
  de cache; `off` desliga. Só guarda o que cabe em metade do disco livre.
  - No cubo da 38a, com 1 GB: gravar uma vez custa de 0 a 3% a mais; `extract_events` de um LandTrendr já gravado, de 31 para 12 s; ler um mapa, de 19
    para 0 s; um derivado do Mann-Kendall, de 18 para 2 s. Disco: 1,0 GB no LandTrendr, 0,56 GB no Mann-Kendall.
  - Achado no caminho: `lagged_correlation` e `interpolate` fazem séries mais longas que as que leem (um valor por mês, por dia), e o bloco não
    contava isso: 5,8 GB com orçamento de 1 GB no cubo de 2048; agora 0,68 GB, e de 56 para 34 s.

**Aceite:** os mesmos bits que em memória; o pico dentro do orçamento num cubo várias vezes maior que ele; sem perda de velocidade no que já cabia.

## Para depois

- Fase 19: `zeit.ai.predict` com fp16 na GPU (2,4× no Siamese, medido) vale para todos os
  modelos de patch; a lat/lon por pixel no `predict` do Presto (hoje: a do centro das amostras);
  TSViT se aparecer demanda; STARFM/ESTARFM para fusão MODIS + Landsat/Sentinel, no lugar de
  difusão (ver também o ImproPhe da Fase 23d).
- `zeit.plot`: medir de verdade o caso de notebook remoto (JupyterHub, Colab), que ficou
  como estimativa no 7a.
- `zeit.harmonize` com as outras etapas do HLS que dependem só da geometria: a normalização
  de BRDF (c-factor de Roy et al. 2016, com os ângulos de cada cena, que o STAC às vezes traz
  em `view:*`) tiraria parte do degrau que sobra. A correção atmosférica comum não cabe: é
  refazer o L2A.
- Depois da Fase 18: o modo Dask para um cubo único maior que uma máquina (`zeit.cluster()`
  sobre o mesmo pareamento, leitura presa à máquina que tem os arquivos, escrita do
  `save_raster` sem a espera entre faixas; o `n_jobs` dentro de um worker foi feito no 20b);
  depois da Fase 20, o mesmo cubo em vários nós de um cluster com o `dask-jobqueue`
  (`SLURMCluster`, com as threads do 20a em cada worker); pausar o ajudante quando o usuário
  volta a usar a máquina; nuvem.
- O que falta do CAST e os folds espaciais do blockCV: virou a Fase 22.

