package affectcontract

import (
	"math"
	"testing"
)

func TestObserveDistinguishesWaitAndHold(t *testing.T) {
	contract, err := New(0.7, 0.1)
	if err != nil {
		t.Fatalf("创建情感契约失败: %v", err)
	}

	wait, err := contract.Observe(Observation{Modality: "T", ProvisionalState: "neutral", CorrectnessProbability: 0.6})
	if err != nil {
		t.Fatalf("首次观察失败: %v", err)
	}
	if wait.Action != ActionWait || wait.CommittedState != nil {
		t.Fatalf("未提交状态应返回 WAIT，实际为 %s", wait.Action)
	}

	commit, err := contract.Observe(Observation{Modality: "A", ProvisionalState: "positive", CorrectnessProbability: 0.8})
	if err != nil {
		t.Fatalf("第二次观察失败: %v", err)
	}
	if commit.Action != ActionCommit {
		t.Fatalf("首次提交应返回 COMMIT，实际为 %s", commit.Action)
	}

	hold, err := contract.Observe(Observation{Modality: "V", ProvisionalState: "positive", CorrectnessProbability: 0.4})
	if err != nil {
		t.Fatalf("终端观察失败: %v", err)
	}
	if hold.Action != ActionHold || hold.CommittedState == nil || *hold.CommittedState != "positive" {
		t.Fatalf("未改变的已提交状态应返回 HOLD，实际为 %s", hold.Action)
	}
}

func TestObserveReturnsHoldBeforeTerminalRevision(t *testing.T) {
	contract, err := New(0.7, 0.2)
	if err != nil {
		t.Fatalf("创建情感契约失败: %v", err)
	}

	if _, err := contract.Observe(Observation{Modality: "T", ProvisionalState: "positive", CorrectnessProbability: 0.8}); err != nil {
		t.Fatalf("首次观察失败: %v", err)
	}
	hold, err := contract.Observe(Observation{Modality: "A", ProvisionalState: "negative", CorrectnessProbability: 0.8})
	if err != nil {
		t.Fatalf("第二次观察失败: %v", err)
	}
	if hold.Action != ActionHold || hold.CommittedState == nil || *hold.CommittedState != "positive" {
		t.Fatalf("未达到修订门槛时应返回 HOLD，实际为 %s", hold.Action)
	}
}

func TestRejectInvalidParameters(t *testing.T) {
	for _, pair := range [][2]float64{{-0.1, 0}, {1.1, 0}, {math.NaN(), 0}, {math.Inf(1), 0}, {0.5, -0.1}, {0.5, 0.6}, {0.5, math.NaN()}, {0.5, math.Inf(1)}} {
		if _, err := New(pair[0], pair[1]); err == nil {
			t.Fatalf("非法参数应被拒绝：%v", pair)
		}
	}
}

func TestThresholdBoundariesAndTwoRevisions(t *testing.T) {
	contract, err := New(0.5, 0.25)
	if err != nil {
		t.Fatal(err)
	}
	for i, step := range []struct {
		observation Observation
		action      Action
	}{
		{Observation{"T", "negative", 0.5}, ActionCommit},
		{Observation{"A", "neutral", 0.75}, ActionRevise},
		{Observation{"V", "positive", 0}, ActionRevise},
	} {
		decision, err := contract.Observe(step.observation)
		if err != nil || decision.Action != step.action || decision.CommittedState == nil || *decision.CommittedState != step.observation.ProvisionalState || decision.Final != (i == 2) {
			t.Fatalf("阈值边界或终端行为错误：%+v，错误：%v", decision, err)
		}
	}
}

func TestInvalidObservationDoesNotChangeState(t *testing.T) {
	contract, _ := New(0.5, 0.1)
	for _, observation := range []Observation{
		{"X", "positive", 0.9}, {"T", "", 0.9}, {"T", " \t", 0.9},
		{"T", "positive", -0.1}, {"T", "positive", 1.1},
		{"T", "positive", math.NaN()}, {"T", "positive", math.Inf(1)},
	} {
		if _, err := contract.Observe(observation); err == nil {
			t.Fatalf("非法观察应被拒绝：%+v", observation)
		}
	}
	decision, err := contract.Observe(Observation{"T", "positive", 0.9})
	if err != nil || len(decision.SeenModalities) != 1 || decision.Action != ActionCommit {
		t.Fatalf("非法观察不得消耗模态：%+v，错误：%v", decision, err)
	}
	if _, err := contract.Observe(Observation{"T", "negative", 0.9}); err == nil {
		t.Fatal("重复模态应被拒绝")
	}
}

func TestTerminalCommitAfterWaitingInEveryOrder(t *testing.T) {
	for _, order := range []string{"TAV", "TVA", "ATV", "AVT", "VTA", "VAT"} {
		contract, _ := New(1, 0)
		for stage, modality := range order {
			decision, err := contract.Observe(Observation{string(modality), "neutral", 0})
			if err != nil {
				t.Fatal(err)
			}
			if stage < 2 && (decision.Action != ActionWait || decision.CommittedState != nil) {
				t.Fatalf("终端前应等待：%+v", decision)
			}
			if stage == 2 && (decision.Action != ActionCommit || !decision.Final || decision.CommittedState == nil || *decision.CommittedState != "neutral") {
				t.Fatalf("终端应强制首次提交：%+v", decision)
			}
		}
	}
}
