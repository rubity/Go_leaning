package main

import (
	"encoding/json"
	"fmt"
	"log"
	"os"

	"github.com/sjwhitworth/golearn/base"
	"github.com/sjwhitworth/golearn/evaluation"
	"github.com/sjwhitworth/golearn/trees"
)

func main() {
	target := "result_class" // coloque aqui o target desejado

	modelPath := fmt.Sprintf("modelos/modelo_%s.json", target)
	dataPath := fmt.Sprintf("ensaio_%s.csv", target)

	// Carregar modelo salvo
	loadedModel := &trees.ID3DecisionTree{}
	modelBytes, err := os.ReadFile(modelPath)
	if err != nil {
		log.Fatalf("Erro ao ler modelo %s: %v", modelPath, err)
	}

	err = json.Unmarshal(modelBytes, loadedModel)
	if err != nil {
		log.Fatalf("Erro ao desserializar modelo: %v", err)
	}

	fmt.Println("📌 Modelo carregado com sucesso!")

	// Carregar dados
	rawData, err := base.ParseCSVToInstances(dataPath, true)
	if err != nil {
		log.Fatalf("Erro ao carregar arquivo %s: %v", dataPath, err)
	}

	// Usar 100% como teste, já que o modelo já foi treinado antes
	predictions, err := loadedModel.Predict(rawData)
	if err != nil {
		log.Fatalf("Erro ao fazer previsões: %v", err)
	}

	confusionMatrix, err := evaluation.GetConfusionMatrix(rawData, predictions)
	if err != nil {
		log.Fatalf("Erro ao gerar matriz de confusão: %v", err)
	}

	fmt.Println("\n===============================")
	fmt.Printf("RESULTADOS PARA: %s\n", target)
	fmt.Println("===============================")

	fmt.Printf("Acurácia: %.3f\n", evaluation.GetAccuracy(confusionMatrix))
	fmt.Println("Matriz de Confusão:")
	fmt.Println(confusionMatrix)
}
