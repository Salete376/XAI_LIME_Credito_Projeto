# Decifrando a Caixa Preta: Tornando Modelos de IA Explicáveis com LIME

## Contextualização do Problema

Modelos preditivos para crédito bancário têm alta precisão, mas frequentemente são questionados sobre o "porquê" de suas decisões. Explicabilidade é essencial para clientes, gerentes e compliance.

## Objetivos

- Construir um modelo preditivo para risco de crédito baseado no dataset Statlog (German Credit Data).
- Aplicar a técnica LIME para gerar explicações locais que evidenciem as características que mais influenciaram cada decisão.
- Analisar a interpretabilidade e discutir limitações e implicações práticas.

## Modelo Preditivo

Utilizamos Random Forest por sua robustez e boa performance em problemas de classificação binária. O dataset contém 1000 amostras com 20 atributos numéricos relacionados ao perfil de crédito.

## Aplicação do LIME

- O LIME foi aplicado para explicar individualmente decisões do modelo para clientes do conjunto de teste.
- Foram geradas explicações locais destacando as 5 características mais impactantes para cada decisão.
- As explicações foram visualizadas e salvas na pasta `outputs`.

## Resultados

- O modelo atingiu uma acurácia aproximada de 0.75 no conjunto de teste.
- As explicações permitiram identificar fatores decisivos, como idade, histórico de crédito e renda.
  
## Limitações e Reflexões

- LIME oferece explicações locais, mas não globais — não substitui uma análise completa do modelo.
- As interpretações dependem da qualidade dos dados e podem variar para instâncias próximas.
- A interpretabilidade melhora a confiança e transparência, importante para uso em compliance e atendimento ao cliente.

## Como Executar

```bash
pip install -r requirements.txt
python src/model_lime.py
