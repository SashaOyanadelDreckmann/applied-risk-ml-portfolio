# Applied Risk & Machine Learning Portfolio

Tres casos reproducibles de **Sasha Oyanadel Dreckmann**: riesgo de mercado, riesgo de crédito y evaluación de machine learning. Implementación preparada con asistencia de IA. Casos de portafolio, no experiencia bancaria ni modelos validados para uso productivo.

## Resultados medidos

| Proyecto | Diseño | Resultado de prueba |
|---|---|---|
| Machine learning | Ridge y Random Forest; selección por MAE en CV de 5 folds sobre entrenamiento | Ridge: MAE **41,51** vs **65,53** del baseline; reducción **36,7%**; 111 observaciones de prueba |
| Credit risk | German Credit: 700 observaciones de entrenamiento y 300 de prueba; selección por Brier en CV de 5 folds | Logística calibrada: ROC-AUC **0,804**, average precision **0,653**, Brier **0,160** vs **0,210** baseline |
| Market risk | Cartera hipotética SPY/IEF/GLD, pesos iguales; ventana previa de 250 sesiones; VaR 97,5% | **2.753** sesiones fuera de ventana inicial; 77 excepciones del VaR histórico (**2,80%**), frente a 95 del normal (**3,45%**) |

Los resultados completos y predicciones están en [`results/`](results/). La selección no se hizo utilizando el desempeño del test. No se ocultaron modelos con peores resultados.

## 1. Machine learning

[`ml_benchmark.py`](ml_benchmark.py) usa el benchmark de regresión diabetes de scikit-learn (442 observaciones). Separa 331/111 registros con semilla 42; ajusta hiperparámetros mediante CV solo en entrenamiento; publica MAE, RMSE, R² y permutation importance. Ridge se selecciona por MAE de validación, aunque Random Forest obtenga un R² de prueba ligeramente superior. Los resultados son un ejercicio metodológico, no una herramienta clínica.

## 2. Credit risk

[`evaluate.py`](evaluate.py) compara regresión logística, regresión logística calibrada con sigmoid y Random Forest sobre OpenML 31 / German Credit. Imputación, escalado y one-hot encoding están contenidos en pipelines. La calibración usa folds internos y vuelve a ajustar el pipeline completo dentro de cada fold. Los modelos se comparan con predicciones out-of-fold; el test no interviene en la selección. Se incluyen probabilidades de prueba e importancia por permutación.

**Interpretación:** la calibración mejora el Brier de CV, pero no el Brier de prueba frente a la logística sin calibrar; se informa esa diferencia. El target good/bad es una etiqueta del benchmark: no equivale a una PD regulatoria a 12 meses.

**Límites:** muestra pequeña, histórica y no representativa de Chile; división aleatoria estratificada porque no hay fechas de originación. No se han evaluado estabilidad temporal, equidad, drift, costos de rechazo, LGD, EAD, IFRS 9 ni uso regulatorio. No desplegar como sistema de decisión crediticia.

## 3. Market risk

El mismo script descarga precios ajustados de SPY, IEF y GLD desde 2015 hasta el corte exclusivo 2026-12-14. Construye una cartera hipotética de pesos iguales con rebalanceo diario, sin costos, en USD. Cada pronóstico utiliza exclusivamente las 250 observaciones anteriores al retorno evaluado. Calcula VaR histórico, Expected Shortfall histórico y VaR normal a 97,5%.

La prueba binomial de cobertura produce p=0,328 para VaR histórico y p=0,0022 para normal. La primera no rechaza la cobertura nominal al 5%; eso **no demuestra** independencia de excepciones ni adecuación global del modelo. La segunda sugiere subestimación de pérdidas de cola. La prueba binomial es de cobertura marginal; no sustituye una validación completa con clustering de excepciones o backtesting de ES.

[`bond_sensitivity.py`](bond_sensitivity.py) añade un bono ilustrativo de nominal 100, cupón anual 4%, plazo 5 años y yield plano 5%. Compara repricing exacto con aproximación de duración y convexidad para shocks ±50, ±100 y ±200 pb. Son supuestos didácticos, no una cartera bancaria real.

## Reproducir

Python 3.14; dependencias exactas en `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python evaluate.py
python ml_benchmark.py
python bond_sensitivity.py
python -m unittest -v
```

Se requiere conexión para OpenML y Yahoo Finance. Los proveedores pueden revisar datos históricos. Se preservan métricas, predicciones y el backtest; el CSV de precios de terceros permanece local y no se redistribuye. La comprobación de ausencia de lookahead necesita ese snapshot local. Los otros cinco tests funcionan sobre los resultados versionados.

## Verificación

Seis pruebas locales aprobadas: precio a la par y monotonía del bono; recálculo de métricas de crédito; selección por entrenamiento; cobertura y consistencia ES/VaR; comprobación de ventanas sin lookahead; recálculo de MAE. Las pruebas verifican propiedades concretas, no certifican un modelo para producción.

## Fuentes

- [German Credit / OpenML 31](https://www.openml.org/d/31)
- [UCI Statlog German Credit](https://archive.ics.uci.edu/dataset/144/statlog+german+credit+data)
- [scikit-learn diabetes dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html)
- [Yahoo Finance](https://finance.yahoo.com/) mediante [yfinance](https://github.com/ranaroussi/yfinance)

Resultados ejecutados el 14 de diciembre de 2026. Uso educativo y de portafolio; sin recomendaciones de inversión.
