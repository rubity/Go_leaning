package main

import (
	"fmt"
	"log"
	"strings"

	"github.com/sjwhitworth/golearn/base"
	"github.com/sjwhitworth/golearn/evaluation"
	"github.com/sjwhitworth/golearn/trees"
)

func main() {
	targets := []string{"result_class", "qc_status", "acao_recomendada"}

	for _, target := range targets {
		fmt.Printf("\n%s\n", strings.Repeat("=", 60))
		fmt.Printf("ANÁLISE PARA: %s\n", target)
		fmt.Printf("%s\n", strings.Repeat("=", 60))

		filename := fmt.Sprintf("ensaio_%s.csv", target)
		rawData, err := base.ParseCSVToInstances(filename, true)
		if err != nil {
			log.Printf("Erro ao carregar %s: %v", filename, err)
			continue
		}
		
		avaliarTarget(rawData, target)
	}
}

func avaliarTarget(data base.FixedDataGrid, target string) {
	// Dividir dados em treino e teste (70/30 como no Python)
	trainData, testData := base.InstancesTrainTestSplit(data, 0.7)

	// USAR DECISION TREE (igual ao Python)
	model := trees.NewID3DecisionTree(0.1) // Valor menor = menos poda, mais complexo

	err := model.Fit(trainData)
	if err != nil {
		log.Printf("Erro ao treinar modelo: %v", err)
		return
	}

	predictions, err := model.Predict(testData)
	if err != nil {
		log.Printf("Erro ao fazer previsões: %v", err)
		return
	}

	confusionMatrix, err := evaluation.GetConfusionMatrix(testData, predictions)
	if err != nil {
		log.Printf("Erro na matriz de confusão: %v", err)
		return
	}

	// 1. Mostrar matriz de confusão formatada
	mostrarMatrizConfusaoFormatada(confusionMatrix)
	
	// 2. Mostrar métricas detalhadas
	mostrarMetricasDetalhadas(confusionMatrix)
	
	// 3. Mostrar resumo geral
	mostrarResumoGeral(confusionMatrix)
	
	// 4. Detectar se modelo está "preguiçoso"
	detectarModeloPreguicoso(confusionMatrix)
}

// ... (mantenha todas as outras funções iguais: mostrarMatrizConfusaoFormatada, mostrarMetricasDetalhadas, etc.)

func mostrarMatrizConfusaoFormatada(confusionMatrix map[string]map[string]int) {
	fmt.Printf("\n%s\n", strings.Repeat("-", 70))
	fmt.Println("MATRIZ DE CONFUSÃO FORMATADA:")
	fmt.Printf("%s\n", strings.Repeat("-", 70))
	
	// Extrair todas as classes
	classes := make([]string, 0, len(confusionMatrix))
	for classe := range confusionMatrix {
		classes = append(classes, classe)
	}
	
	// Cabeçalho
	fmt.Printf("%-25s", "Real → Predito")
	for _, classe := range classes {
		fmt.Printf(" %-15s", truncateString(classe, 12))
	}
	fmt.Printf(" %-10s\n", "TOTAL")
	
	// Linhas da matriz
	for _, classeReal := range classes {
		fmt.Printf("%-25s", truncateString(classeReal, 23))
		totalLinha := 0
		for _, classePred := range classes {
			valor := confusionMatrix[classeReal][classePred]
			fmt.Printf(" %-15d", valor)
			totalLinha += valor
		}
		fmt.Printf(" %-10d\n", totalLinha)
	}
	
	// Rodapé com totais
	fmt.Printf("%-25s", "TOTAL")
	totalGeral := 0
	for _, classePred := range classes {
		totalColuna := 0
		for _, classeReal := range classes {
			totalColuna += confusionMatrix[classeReal][classePred]
		}
		fmt.Printf(" %-15d", totalColuna)
		totalGeral += totalColuna
	}
	fmt.Printf(" %-10d\n", totalGeral)
}

func mostrarMetricasDetalhadas(confusionMatrix map[string]map[string]int) {
	fmt.Printf("\n%s\n", strings.Repeat("-", 90))
	fmt.Println("MÉTRICAS POR CLASSE:")
	fmt.Printf("%s\n", strings.Repeat("-", 90))
	
	classes := make([]string, 0, len(confusionMatrix))
	for classe := range confusionMatrix {
		classes = append(classes, classe)
	}
	
	fmt.Printf("%-35s %-10s %-10s %-10s %-8s %-8s %-8s\n", 
		"CLASSE", "PRECISÃO", "RECALL", "F1", "TP", "FP", "FN")
	
	for _, classe := range classes {
		tp := confusionMatrix[classe][classe]
		
		// Calcular FP (outras classes prevendo esta classe)
		fp := 0
		for outraClasse, counts := range confusionMatrix {
			if outraClasse != classe {
				fp += counts[classe]
			}
		}
		
		// Calcular FN (esta classe prevendo outras classes)
		fn := 0
		for classePred, count := range confusionMatrix[classe] {
			if classePred != classe {
				fn += count
			}
		}
		
		// Calcular métricas com proteção contra divisão por zero
		precision := calcularMetrica(tp, tp+fp)
		recall := calcularMetrica(tp, tp+fn)
		f1 := calcularF1Score(precision, recall)
		
		// Destacar métricas ruins
		classeFormatada := truncateString(classe, 32)
		if recall == 0 {
			classeFormatada = "❌ " + classeFormatada
		} else if recall == 1.0 {
			classeFormatada = "⚠️ " + classeFormatada
		}
		
		fmt.Printf("%-35s %-10.3f %-10.3f %-10.3f %-8d %-8d %-8d\n",
			classeFormatada, precision, recall, f1, tp, fp, fn)
	}
}

func mostrarResumoGeral(confusionMatrix map[string]map[string]int) {
	fmt.Printf("\n%s\n", strings.Repeat("-", 50))
	fmt.Println("RESUMO GERAL:")
	fmt.Printf("%s\n", strings.Repeat("-", 50))
	
	totalPrevisoes := 0
	totalAcertos := 0
	
	for classeReal, predicoes := range confusionMatrix {
		for classePred, count := range predicoes {
			totalPrevisoes += count
			if classeReal == classePred {
				totalAcertos += count
			}
		}
	}
	
	acuracia := calcularMetrica(totalAcertos, totalPrevisoes)
	
	status := "✅"
	if acuracia < 0.6 {
		status = "⚠️"
	}
	if acuracia < 0.4 {
		status = "❌"
	}
	
	fmt.Printf("%s Acurácia Geral: %.3f (%d/%d)\n", status, acuracia, totalAcertos, totalPrevisoes)
	fmt.Printf("Total de Previsões: %d\n", totalPrevisoes)
	fmt.Printf("Previsões Corretas: %d\n", totalAcertos)
	fmt.Printf("Previsões Incorretas: %d\n", totalPrevisoes-totalAcertos)
}

func detectarModeloPreguicoso(confusionMatrix map[string]map[string]int) {
	fmt.Printf("\n%s\n", strings.Repeat("!", 50))
	fmt.Println("DIAGNÓSTICO DO MODELO:")
	fmt.Printf("%s\n", strings.Repeat("!", 50))
	
	classes := make([]string, 0, len(confusionMatrix))
	for classe := range confusionMatrix {
		classes = append(classes, classe)
	}
	
	// Verificar se alguma classe tem recall 1.000 (prevê tudo como uma classe)
	for _, classe := range classes {
		tp := confusionMatrix[classe][classe]
		fn := 0
		for classePred, count := range confusionMatrix[classe] {
			if classePred != classe {
				fn += count
			}
		}
		
		recall := calcularMetrica(tp, tp+fn)
		
		if recall == 1.0 {
			fmt.Printf("⚠️  CLASSE '%s': Recall = 1.000\n", truncateString(classe, 30))
			fmt.Printf("   → O modelo está prevendo TUDO como esta classe!\n")
			fmt.Printf("   → Possível desbalanceamento extremo ou overfitting\n")
		}
	}
	
	// Contar classes com acurácia zero
	classesComZero := 0
	for _, classe := range classes {
		if confusionMatrix[classe][classe] == 0 {
			classesComZero++
		}
	}
	
	if classesComZero >= len(classes)-1 {
		fmt.Printf("🚨 ALERTA: %d de %d classes têm acurácia ZERO\n", classesComZero, len(classes))
		fmt.Printf("   → Modelo está apenas prevendo a classe majoritária\n")
		fmt.Printf("   → Necessário: Balanceamento de dados ou modelo diferente\n")
	}
}

// Funções auxiliares
func calcularMetrica(numerador, denominador int) float64 {
	if denominador == 0 {
		return 0.0
	}
	return float64(numerador) / float64(denominador)
}

func calcularF1Score(precision, recall float64) float64 {
	if precision+recall == 0 {
		return 0.0
	}
	return 2 * (precision * recall) / (precision + recall)
}

func truncateString(s string, length int) string {
	if len(s) <= length {
		return s
	}
	return s[:length-3] + "..."
}