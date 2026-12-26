package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"github.com/Sun668/AMAC/models/go/internal/tools"
	"os"
)

type observation struct {
	Modality    string  `json:"modality"`
	State       string  `json:"provisional_state"`
	Probability float64 `json:"correctness_probability"`
}
type record struct {
	SessionID    string        `json:"session_id"`
	Threshold    float64       `json:"threshold"`
	Margin       float64       `json:"margin"`
	Observations []observation `json:"observations"`
}
type result struct {
	Code      int               `json:"code"`
	Message   string            `json:"message"`
	SessionID string            `json:"session_id"`
	Responses []json.RawMessage `json:"responses"`
}

func run() error {
	if len(os.Args) != 5 || os.Args[1] != "--input" || os.Args[3] != "--output" {
		return fmt.Errorf("必须提供输入文件和输出文件")
	}
	input, err := os.Open(os.Args[2])
	if err != nil {
		return fmt.Errorf("无法打开回放输入")
	}
	defer input.Close()
	output, err := os.OpenFile(os.Args[4], os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return fmt.Errorf("回放输出已存在或无法创建")
	}
	defer output.Close()
	encoder := json.NewEncoder(output)
	scanner := bufio.NewScanner(input)
	scanner.Buffer(make([]byte, 4096), 1024*1024)
	tool := tools.NewAffectContractTool()
	count := 0
	execute := func(args map[string]interface{}) (json.RawMessage, error) {
		raw, e := json.Marshal(args)
		if e != nil {
			return nil, fmt.Errorf("回放请求编码失败")
		}
		text, e := tool.Execute(context.Background(), raw)
		if e != nil {
			return nil, fmt.Errorf("契约执行失败：%s", e)
		}
		var status struct {
			Code int `json:"code"`
		}
		if json.Unmarshal([]byte(text), &status) != nil || status.Code != 0 {
			return nil, fmt.Errorf("契约响应无效")
		}
		return json.RawMessage(text), nil
	}
	for scanner.Scan() {
		var row record
		if json.Unmarshal(scanner.Bytes(), &row) != nil {
			return fmt.Errorf("回放输入不是合法记录")
		}
		if len(row.Observations) != 3 {
			return fmt.Errorf("每个回放会话必须有三次观察")
		}
		if _, e := execute(map[string]interface{}{"operation": "start", "session_id": row.SessionID, "threshold": row.Threshold, "margin": row.Margin}); e != nil {
			return e
		}
		responses := make([]json.RawMessage, 0, 3)
		for _, obs := range row.Observations {
			response, e := execute(map[string]interface{}{"operation": "observe", "session_id": row.SessionID, "modality": obs.Modality, "provisional_state": obs.State, "correctness_probability": obs.Probability})
			if e != nil {
				return e
			}
			responses = append(responses, response)
		}
		if e := encoder.Encode(result{Code: 0, Message: "会话回放完成", SessionID: row.SessionID, Responses: responses}); e != nil {
			return fmt.Errorf("回放结果写入失败")
		}
		if _, e := execute(map[string]interface{}{"operation": "reset", "session_id": row.SessionID}); e != nil {
			return e
		}
		count++
	}
	if scanner.Err() != nil {
		return fmt.Errorf("回放输入读取失败")
	}
	if output.Sync() != nil {
		return fmt.Errorf("回放输出落盘失败")
	}
	return json.NewEncoder(os.Stdout).Encode(map[string]interface{}{"code": 0, "message": "Go 全量回放执行完成", "sessions": count, "observations": count * 3})
}
func main() {
	if err := run(); err != nil {
		json.NewEncoder(os.Stderr).Encode(map[string]interface{}{"code": 1, "message": err.Error()})
		os.Exit(1)
	}
}
