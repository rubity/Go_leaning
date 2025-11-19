package main

import (
	"encoding/json"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/sjwhitworth/golearn/base"
	"github.com/sjwhitworth/golearn/evaluation"
	"github.com/sjwhitworth/golearn/trees"
)

func main() {
	targets := []string{"result_class", "qc_status", "acao_recomendada"}

	// Criar pasta para salvar modelos
	os.Mkdir("modelos", 0755)

	for _, target := range targets {
		fmt.Printf("\n%s\n", strings.Repeat("=", 60))
		fmt.Printf("TREINANDO PARA: %s\n", target)
		fmt.Printf("%s\n", strings.Repeat("=", 60))

		filename := fmt.Sprintf("ensaio_%s.csv", target)
		rawData, err := base.ParseCSVToInstances(filename, true)
		if err != nil {
			log.Printf("Erro ao carregar %s: %v", filename, err)
			continue
		}

		treinarSalvar(rawData, target)
	}
}

func treinarSalvar(data base.FixedDataGrid, target string) {
	// Split 70/30
	trainData, testData := base.InstancesTrainTestSplit(data, 0.7)

	// Modelo
	model := trees.NewC45DecisionTree()

	err := model.Fit(trainData)
	
	if err != nil {
		log.Printf("Erro ao treinar modelo (%s): %v", target, err)
		return
	}

	// Salvar modelo como JSON
	path := fmt.Sprintf("modelos/modelo_%s.json", target)

	jsonBytes, err := json.MarshalIndent(model, "", "  ")
	if err != nil {
		log.Printf("Erro ao serializar modelo (%s): %v", target, err)
		return
	}

	err = os.WriteFile(path, jsonBytes, 0644)
	if err != nil {
		log.Printf("Erro ao salvar modelo (%s): %v", target, err)
		return
	}

	fmt.Printf("📦 Modelo salvo em: %s\n", path)

	// Teste rápido
	predictions, err := model.Predict(testData)
	if err != nil {
		log.Printf("Erro ao prever (%s): %v", target, err)
		return
	}

	confusionMatrix, _ := evaluation.GetConfusionMatrix(testData, predictions)
	fmt.Printf("Acurácia (%s): %.3f\n",
		target,
		evaluation.GetAccuracy(confusionMatrix))
}
