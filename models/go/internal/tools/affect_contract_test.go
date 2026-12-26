package tools

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"
)

func callContract(t *testing.T, tool *AffectContractTool, raw string, wantCode int) affectContractResponse {
	t.Helper()
	value, err := tool.Execute(context.Background(), json.RawMessage(raw))
	var response affectContractResponse
	if decodeErr := json.Unmarshal([]byte(value), &response); decodeErr != nil {
		t.Fatalf("响应不是合法 JSON：%q，错误：%v", value, decodeErr)
	}
	if response.Code != wantCode || strings.TrimSpace(response.Message) == "" {
		t.Fatalf("响应状态错误：%s", value)
	}
	if (err == nil) != (wantCode == 0) {
		t.Fatalf("Go 错误信号与 JSON 状态不一致：%s，错误：%v", value, err)
	}
	if err != nil && err.Error() != response.Message {
		t.Fatalf("错误信息不一致：%s，错误：%v", value, err)
	}
	return response
}

func TestRejectMalformedOrIncompleteRequests(t *testing.T) {
	requests := []string{
		``, `null`, `[]`, `{`,
		`{"operation":"reset","session_id":"x"} {}`,
		`{"operation":"reset","session_id":"x"} trailing`,
		`{"operation":"reset","session_id":"x","unknown":1}`,
		`{"operation":"reset","session_id":"  "}`,
		`{"operation":"start","session_id":"x","margin":0}`,
		`{"operation":"start","session_id":"x","threshold":0}`,
		`{"operation":"start","session_id":"x","threshold":null,"margin":0}`,
		`{"operation":"start","session_id":"x","threshold":0,"margin":null}`,
		`{"operation":"start","session_id":"x","threshold":"0","margin":0}`,
		`{"operation":"start","session_id":"x","threshold":1.1,"margin":0}`,
		`{"operation":"start","session_id":"x","threshold":0.9,"margin":0.2}`,
		`{"operation":"start","session_id":"x","threshold":0.1,"margin":-0.1}`,
		`{"operation":"observe","session_id":"x","modality":"T","provisional_state":"positive"}`,
		`{"operation":"observe","session_id":"x","modality":"T","provisional_state":"positive","correctness_probability":null}`,
		`{"operation":"observe","session_id":"x","modality":"T","provisional_state":"positive","correctness_probability":"0.9"}`,
		`{"operation":"invalid","session_id":"x"}`,
	}
	for _, request := range requests {
		t.Run(request, func(t *testing.T) {
			callContract(t, NewAffectContractTool(), request, 400)
		})
	}
}

func TestMissingProbabilityDoesNotConsumeModality(t *testing.T) {
	tool := NewAffectContractTool()
	callContract(t, tool, `{"operation":"start","session_id":"x","threshold":0.7,"margin":0.1}`, 0)
	for _, request := range []string{
		`{"operation":"observe","session_id":"x","modality":"T","provisional_state":"positive"}`,
		`{"operation":"observe","session_id":"x","modality":"T","provisional_state":"positive","correctness_probability":null}`,
		`{"operation":"observe","session_id":"x","modality":"T","provisional_state":" ","correctness_probability":0.9}`,
		`{"operation":"observe","session_id":"x","modality":"T","provisional_state":"positive","correctness_probability":1.1}`,
	} {
		callContract(t, tool, request, 400)
	}
	response := callContract(t, tool, `{"operation":"observe","session_id":"x","modality":"T","provisional_state":"positive","correctness_probability":0.9}`, 0)
	if response.Decision == nil || response.Decision.Action != "COMMIT" || len(response.Decision.SeenModalities) != 1 {
		t.Fatalf("拒绝非法输入后会话状态不应改变：%+v", response)
	}
}

func TestDuplicateStartPreservesThresholdAndState(t *testing.T) {
	tool := NewAffectContractTool()
	callContract(t, tool, `{"operation":"start","session_id":"x","threshold":0.8,"margin":0.1}`, 0)
	callContract(t, tool, `{"operation":"observe","session_id":"x","modality":"T","provisional_state":"positive","correctness_probability":0.9}`, 0)
	callContract(t, tool, `{"operation":"start","session_id":"x","threshold":0.1,"margin":0}`, 409)
	response := callContract(t, tool, `{"operation":"observe","session_id":"x","modality":"A","provisional_state":"negative","correctness_probability":0.2}`, 0)
	if response.Decision == nil || response.Decision.Action != "HOLD" || response.Decision.CommittedState == nil || *response.Decision.CommittedState != "positive" || len(response.Decision.SeenModalities) != 2 {
		t.Fatalf("重复创建不得覆盖阈值或会话历史：%+v", response)
	}
	final := callContract(t, tool, `{"operation":"observe","session_id":"x","modality":"V","provisional_state":"negative","correctness_probability":0}`, 0)
	if final.Decision == nil || !final.Decision.Final || final.Decision.Action != "REVISE" {
		t.Fatalf("终端仍应强制修订：%+v", final)
	}
	callContract(t, tool, `{"operation":"reset","session_id":"x"}`, 0)
	callContract(t, tool, `{"operation":"reset","session_id":"x"}`, 0)
	callContract(t, tool, `{"operation":"observe","session_id":"x","modality":"T","provisional_state":"positive","correctness_probability":1}`, 404)
	callContract(t, tool, `{"operation":"start","session_id":"x","threshold":0.1,"margin":0}`, 0)
}

func TestExplicitZeroIsValid(t *testing.T) {
	tool := NewAffectContractTool()
	callContract(t, tool, `{"operation":"start","session_id":"x","threshold":0,"margin":0}`, 0)
	response := callContract(t, tool, `{"operation":"observe","session_id":"x","modality":"T","provisional_state":"neutral","correctness_probability":0}`, 0)
	if response.Decision == nil || response.Decision.Action != "COMMIT" {
		t.Fatalf("明确提供的零概率在零阈值下有效：%+v", response)
	}
}

func TestConcurrentDuplicateStart(t *testing.T) {
	tool := NewAffectContractTool()
	codes := make(chan int, 2)
	var group sync.WaitGroup
	for i := 0; i < 2; i++ {
		group.Add(1)
		go func() {
			defer group.Done()
			value, _ := tool.Execute(context.Background(), json.RawMessage(`{"operation":"start","session_id":"x","threshold":0.5,"margin":0.1}`))
			var response affectContractResponse
			if err := json.Unmarshal([]byte(value), &response); err != nil {
				codes <- -1
				return
			}
			codes <- response.Code
		}()
	}
	group.Wait()
	close(codes)
	counts := map[int]int{}
	for code := range codes {
		counts[code]++
	}
	if counts[0] != 1 || counts[409] != 1 {
		t.Fatalf("并发创建应只成功一次：%v", counts)
	}
}

func TestSchemaRequiresOperationFields(t *testing.T) {
	schema := NewAffectContractTool().Definition().InputSchema
	if schema["additionalProperties"] != false {
		t.Fatal("工具定义必须拒绝未知字段")
	}
	branches := schema["oneOf"].([]interface{})
	for _, value := range branches {
		branch := value.(map[string]interface{})
		operation := branch["properties"].(map[string]interface{})["operation"].(map[string]interface{})["const"]
		if operation == "observe" {
			for _, required := range branch["required"].([]string) {
				if required == "correctness_probability" {
					return
				}
			}
		}
	}
	t.Fatal("工具定义必须将观察概率标为必填")
}

func FuzzExecuteReturnsJSON(f *testing.F) {
	for _, seed := range []string{`{}`, `null`, `{"operation":"start","session_id":"x","threshold":0,"margin":0}`, `{"operation":"observe","session_id":"x"}`} {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, raw string) {
		value, err := NewAffectContractTool().Execute(context.Background(), json.RawMessage(raw))
		var response affectContractResponse
		if json.Unmarshal([]byte(value), &response) != nil || response.Message == "" || (err == nil) != (response.Code == 0) {
			t.Fatalf("所有请求均应得到一致的 JSON 响应：%q", value)
		}
	})
}
