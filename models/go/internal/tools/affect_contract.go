package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"strings"
	"sync"

	"github.com/Sun668/AMAC/models/go/internal/affectcontract"
	"github.com/Sun668/AMAC/models/go/internal/approval"
	"github.com/Sun668/AMAC/models/go/internal/schema"
)

type AffectContractTool struct {
	mu       sync.Mutex
	sessions map[string]*affectcontract.Contract
}

type affectContractArgs struct {
	Operation              string   `json:"operation"`
	SessionID              string   `json:"session_id"`
	Threshold              *float64 `json:"threshold"`
	Margin                 *float64 `json:"margin"`
	Modality               string   `json:"modality"`
	ProvisionalState       string   `json:"provisional_state"`
	CorrectnessProbability *float64 `json:"correctness_probability"`
}

type affectContractResponse struct {
	Code     int                      `json:"code"`
	Message  string                   `json:"message"`
	Decision *affectcontract.Decision `json:"decision,omitempty"`
}

func NewAffectContractTool() *AffectContractTool {
	return &AffectContractTool{sessions: make(map[string]*affectcontract.Contract)}
}

func (t *AffectContractTool) Name() string { return "affect_contract" }

func (t *AffectContractTool) Definition() schema.ToolDefinition {
	return schema.ToolDefinition{
		Name:        t.Name(),
		Description: "执行异步多模态情感提交契约。先 start 冻结阈值，再按到达顺序 observe；第三模态强制提交完整状态。",
		InputSchema: map[string]interface{}{
			"type": "object",
			"properties": map[string]interface{}{
				"operation":               map[string]interface{}{"type": "string", "enum": []string{"start", "observe", "reset"}},
				"session_id":              map[string]interface{}{"type": "string"},
				"threshold":               map[string]interface{}{"type": "number", "minimum": 0, "maximum": 1},
				"margin":                  map[string]interface{}{"type": "number", "minimum": 0, "maximum": 1},
				"modality":                map[string]interface{}{"type": "string", "enum": []string{"T", "A", "V"}},
				"provisional_state":       map[string]interface{}{"type": "string"},
				"correctness_probability": map[string]interface{}{"type": "number", "minimum": 0, "maximum": 1},
			},
			"required":             []string{"operation", "session_id"},
			"additionalProperties": false,
			"oneOf": []interface{}{
				map[string]interface{}{"properties": map[string]interface{}{"operation": map[string]interface{}{"const": "start"}}, "required": []string{"threshold", "margin"}},
				map[string]interface{}{"properties": map[string]interface{}{"operation": map[string]interface{}{"const": "observe"}}, "required": []string{"modality", "provisional_state", "correctness_probability"}},
				map[string]interface{}{"properties": map[string]interface{}{"operation": map[string]interface{}{"const": "reset"}}},
			},
		},
	}
}

func (t *AffectContractTool) Execute(_ context.Context, raw json.RawMessage) (string, error) {
	var input affectContractArgs
	decoder := json.NewDecoder(bytes.NewReader(raw))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&input); err != nil {
		return affectError(400, "情感契约参数必须是字段和类型正确的 JSON 对象")
	}
	if decoder.Decode(new(interface{})) != io.EOF {
		return affectError(400, "情感契约请求只能包含一个 JSON 对象")
	}
	if strings.TrimSpace(input.SessionID) == "" {
		return affectError(400, "情感契约会话标识不能为空")
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	switch input.Operation {
	case "start":
		if input.Threshold == nil || input.Margin == nil {
			return affectError(400, "创建会话必须明确提供提交阈值和修订边际，且不能为 null")
		}
		if _, exists := t.sessions[input.SessionID]; exists {
			return affectError(409, "情感契约会话已存在，请先执行 reset 后再创建")
		}
		contract, err := affectcontract.New(*input.Threshold, *input.Margin)
		if err != nil {
			return affectError(400, err.Error())
		}
		t.sessions[input.SessionID] = contract
		return marshalAffectResponse(affectContractResponse{Code: 0, Message: "情感契约会话已建立"})
	case "observe":
		if input.CorrectnessProbability == nil {
			return affectError(400, "观察必须明确提供当前正确概率，且不能为 null")
		}
		contract, ok := t.sessions[input.SessionID]
		if !ok {
			return affectError(404, "情感契约会话不存在，请先执行 start")
		}
		decision, err := contract.Observe(affectcontract.Observation{Modality: input.Modality, ProvisionalState: input.ProvisionalState, CorrectnessProbability: *input.CorrectnessProbability})
		if err != nil {
			return affectError(400, err.Error())
		}
		return marshalAffectResponse(affectContractResponse{Code: 0, Message: "情感契约决策完成", Decision: &decision})
	case "reset":
		delete(t.sessions, input.SessionID)
		return marshalAffectResponse(affectContractResponse{Code: 0, Message: "情感契约会话已重置"})
	default:
		return affectError(400, "情感契约操作必须是 start、observe 或 reset")
	}
}

func marshalAffectResponse(response affectContractResponse) (string, error) {
	encoded, err := json.Marshal(response)
	if err != nil {
		return affectError(500, "情感契约结果序列化失败")
	}
	return string(encoded), nil
}

// Preserve the Go error signal while also returning a usable JSON error envelope.
func affectError(code int, message string) (string, error) {
	encoded, _ := json.Marshal(affectContractResponse{Code: code, Message: message})
	return string(encoded), errors.New(message)
}

func (t *AffectContractTool) RiskLevel() approval.RiskLevel { return approval.RiskSafe }
