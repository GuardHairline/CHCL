import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import seaborn as sns

plt.rcParams['font.family'] = ['DejaVu Sans', 'SimHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

class CMoEVisualizer:

    TASK_DISPLAY_NAMES = {
        'masc': 'ASC',
        'mate': 'ATE',
        'mner': 'NER',
        'mabsa': 'ABSA',
    }

    def __init__(self, num_experts: int = 24, num_tasks: int = 8,
                 save_dir: Optional[str] = None):

        self.num_experts = num_experts
        self.num_tasks = num_tasks
        self.save_dir = Path(save_dir) if save_dir else None

        self.expert_activation_history: List[Dict[str, torch.Tensor]] = []
        self.router_gate_history: List[Dict[str, bool]] = []
        self.gate_value_history: List[float] = []
        self.frozen_experts_history: List[List[str]] = []
        self.task_names: List[str] = []
        self.mode_names: List[str] = []

    @classmethod
    def from_train_info_path(cls, train_info_path: str,
                             num_experts: int = 24,
                             num_tasks: int = 8) -> 'CMoEVisualizer':

        save_dir = str(Path(train_info_path).parent)
        return cls(num_experts=num_experts, num_tasks=num_tasks, save_dir=save_dir)

    def set_save_dir_from_train_info(self, train_info_path: str):

        self.save_dir = Path(train_info_path).parent

    def set_save_dir(self, save_dir: str):

        self.save_dir = Path(save_dir)

    def record_task_start(self, task_name: str, mode: str,
                          active_gates: Dict[str, bool]):

        self.task_names.append(task_name)
        self.mode_names.append(mode)
        self.router_gate_history.append(active_gates.copy())

    def record_task_end(self, task_name: str,
                        expert_activations: Dict[str, float],
                        gate_value: Optional[float],
                        frozen_experts: List[str]):

        self.expert_activation_history.append(expert_activations.copy())
        if gate_value is not None:
            self.gate_value_history.append(gate_value)
        self.frozen_experts_history.append(frozen_experts.copy())

    def plot_expert_activation_heatmap(self,
                                       figsize: Tuple[int, int] = (14, 6),
                                       save_name: Optional[str] = None) -> plt.Figure:

        if not self.expert_activation_history:
            raise ValueError("No expert activation data recorded")

        n_tasks = len(self.expert_activation_history)
        expert_names = list(self.expert_activation_history[0].keys())
        n_experts = len(expert_names)

        data = np.zeros((n_tasks, n_experts))
        for i, activations in enumerate(self.expert_activation_history):
            for j, name in enumerate(expert_names):
                data[i, j] = activations.get(name, 0)

        fig, ax = plt.subplots(figsize=figsize)

        im = ax.imshow(data, aspect='auto', cmap='YlOrRd')

        ax.set_xticks(np.arange(n_experts))
        ax.set_yticks(np.arange(n_tasks))

        ax.set_xticklabels([f'E{i}' for i in range(n_experts)], fontsize=8)

        y_labels = []
        for i in range(n_tasks):
            task = self.task_names[i] if i < len(self.task_names) else f'T{i}'
            mode = self.mode_names[i] if i < len(self.mode_names) else ''
            mode_suffix = '(T)' if mode == 'text_only' else '(M)' if mode == 'multimodal' else ''
            display = self.TASK_DISPLAY_NAMES.get(task, task.upper())
            y_labels.append(f'{display}{mode_suffix}')
        ax.set_yticklabels(y_labels, fontsize=10)

        for i in range(n_tasks):
            for j in range(n_experts):
                val = data[i, j]
                if val > 0.01:
                    text_color = 'white' if val > 0.5 else 'black'
                    ax.text(j, i, f'{val:.0%}', ha='center', va='center',
                           fontsize=6, color=text_color)

        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Activation Ratio', fontsize=10)

        ax.set_xlabel('Expert Index', fontsize=12)
        ax.set_ylabel('Task (Mode)', fontsize=12)
        ax.set_title('Expert Activation Heatmap Across Tasks', fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save_name and self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')

        return fig

    def plot_router_gate_activation(self,
                                    figsize: Tuple[int, int] = (12, 6),
                                    save_name: Optional[str] = None) -> plt.Figure:

        if not self.router_gate_history:
            raise ValueError("No router gate data recorded")

        gate_names = list(self.router_gate_history[0].keys())
        n_gates = len(gate_names)
        n_steps = len(self.router_gate_history)

        data = np.zeros((n_steps, n_gates))
        for i, gate_states in enumerate(self.router_gate_history):
            for j, gate_name in enumerate(gate_names):
                data[i, j] = 1 if gate_states.get(gate_name, False) else 0

        fig, ax = plt.subplots(figsize=figsize)

        cmap = LinearSegmentedColormap.from_list('freeze_active',
                                                  ['#B8D4E3', '#FF5252'])

        im = ax.imshow(data, aspect='auto', cmap=cmap, vmin=0, vmax=1)

        ax.set_xticks(np.arange(n_gates))
        ax.set_yticks(np.arange(n_steps))

        gate_labels = [f'Gate_{self.TASK_DISPLAY_NAMES.get(g, g)}'
                       for g in gate_names]
        ax.set_xticklabels(gate_labels, fontsize=10)

        y_labels = []
        for i in range(n_steps):
            task = self.task_names[i] if i < len(self.task_names) else f'T{i}'
            mode = self.mode_names[i] if i < len(self.mode_names) else ''
            mode_suffix = '(T)' if mode == 'text_only' else '(M)'
            display = self.TASK_DISPLAY_NAMES.get(task, task.upper())
            y_labels.append(f'Step{i}: {display}{mode_suffix}')
        ax.set_yticklabels(y_labels, fontsize=9)

        for i in range(n_steps):
            for j in range(n_gates):
                if data[i, j] == 1:
                    status = 'ON'
                    color = 'white'
                    fontweight = 'bold'
                else:
                    status = 'OFF'
                    color = '#666666'
                    fontweight = 'normal'
                ax.text(j, i, status, ha='center', va='center',
                       fontsize=10, color=color, fontweight=fontweight)

        legend_patches = [
            mpatches.Patch(color='#FF5252', label='Active (Training)'),
            mpatches.Patch(color='#B8D4E3', label='Frozen')
        ]
        ax.legend(handles=legend_patches, loc='upper right',
                 bbox_to_anchor=(1.2, 1))

        ax.set_xlabel('Router Gate', fontsize=12)
        ax.set_ylabel('Training Step', fontsize=12)
        ax.set_title('Task-Specific Router Gate Activation',
                    fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save_name and self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')

        return fig

    def plot_gate_value_evolution(self,
                                  figsize: Tuple[int, int] = (10, 5),
                                  save_name: Optional[str] = None) -> plt.Figure:

        if not self.gate_value_history:
            raise ValueError("No gate value data recorded")

        fig, ax = plt.subplots(figsize=figsize)

        n_points = len(self.gate_value_history)
        x = np.arange(n_points)
        y = np.array(self.gate_value_history)

        ax.plot(x, y, 'o-', linewidth=2, markersize=10,
                color='#2E86AB', label='σ(g) - Gate Value')

        ax.fill_between(x, 0, y, alpha=0.3, color='#2E86AB')

        text_only_end = 0
        for i, mode in enumerate(self.mode_names):
            if mode == 'text_only':
                text_only_end = i
            else:
                break

        if text_only_end > 0 and text_only_end < n_points - 1:
            ax.axvline(x=text_only_end + 0.5, color='red', linestyle='--',
                      linewidth=2, label='Modality Switch')
            ax.annotate('Text → Multimodal',
                       xy=(text_only_end + 0.5, max(y) * 0.8),
                       fontsize=10, color='red',
                       ha='center')

        x_labels = []
        for i in range(n_points):
            task = self.task_names[i] if i < len(self.task_names) else f'T{i}'
            display = self.TASK_DISPLAY_NAMES.get(task, task.upper())
            x_labels.append(f'T{i+1}\n{display}')
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9)

        ax.set_ylim(0, 1.0)
        ax.set_ylabel('Gate Value σ(g)', fontsize=12)
        ax.set_xlabel('Task', fontsize=12)
        ax.set_title('Residual Gate Value Evolution', fontsize=14, fontweight='bold')

        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left')

        ax.text(0.02, 0.98, 'Lower = More Text Features\nHigher = More Fusion',
               transform=ax.transAxes, fontsize=9, va='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout()

        if save_name and self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')

        return fig

    def plot_expert_freeze_accumulation(self,
                                        figsize: Tuple[int, int] = (10, 5),
                                        save_name: Optional[str] = None) -> plt.Figure:

        if not self.frozen_experts_history:
            raise ValueError("No frozen expert data recorded")

        fig, ax = plt.subplots(figsize=figsize)

        n_steps = len(self.frozen_experts_history)
        x = np.arange(n_steps)
        frozen_counts = [len(experts) for experts in self.frozen_experts_history]

        ax.fill_between(x, 0, frozen_counts, alpha=0.4, color='#4ECDC4',
                       label='Frozen Experts')
        ax.plot(x, frozen_counts, 'o-', linewidth=2, markersize=10,
               color='#1A535C', label='Frozen Count')

        available = [self.num_experts - c for c in frozen_counts]
        ax.fill_between(x, frozen_counts, self.num_experts, alpha=0.3,
                       color='#FF6B6B', label='Available Experts')

        x_labels = []
        for i in range(n_steps):
            task = self.task_names[i] if i < len(self.task_names) else f'T{i}'
            display = self.TASK_DISPLAY_NAMES.get(task, task.upper())
            x_labels.append(f'T{i+1}\n{display}')
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=9)

        ax.set_ylim(0, self.num_experts + 2)
        ax.set_ylabel('Number of Experts', fontsize=12)
        ax.set_xlabel('Task', fontsize=12)
        ax.set_title('Expert Pool Freeze Accumulation', fontsize=14, fontweight='bold')

        ax.axhline(y=self.num_experts, color='gray', linestyle='--',
                  linewidth=1, alpha=0.7)
        ax.text(n_steps-1, self.num_experts + 0.5,
               f'Total: {self.num_experts}', fontsize=10, ha='right')

        for i, (frozen, avail) in enumerate(zip(frozen_counts, available)):
            pct = (frozen / self.num_experts) * 100
            ax.annotate(f'{pct:.0f}%', xy=(i, frozen),
                       xytext=(0, 5), textcoords='offset points',
                       ha='center', fontsize=8, fontweight='bold')

        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_name and self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(self.save_dir / save_name, dpi=300, bbox_inches='tight')

        return fig

    def plot_all(self, save_prefix: str = 'cmoe') -> Dict[str, plt.Figure]:

        figures = {}

        if self.expert_activation_history:
            figures['expert_heatmap'] = self.plot_expert_activation_heatmap(
                save_name=f'{save_prefix}_expert_heatmap.png'
            )

        if self.router_gate_history:
            figures['router_activation'] = self.plot_router_gate_activation(
                save_name=f'{save_prefix}_router_activation.png'
            )

        if self.gate_value_history:
            figures['gate_evolution'] = self.plot_gate_value_evolution(
                save_name=f'{save_prefix}_gate_evolution.png'
            )

        if self.frozen_experts_history:
            figures['freeze_accumulation'] = self.plot_expert_freeze_accumulation(
                save_name=f'{save_prefix}_freeze_accumulation.png'
            )

        return figures

    def save_data(self, filepath: str):

        import json

        data = {
            'task_names': self.task_names,
            'mode_names': self.mode_names,
            'router_gate_history': self.router_gate_history,
            'gate_value_history': self.gate_value_history,
            'frozen_experts_history': self.frozen_experts_history,
            'expert_activation_history': [
                {k: float(v) for k, v in act.items()}
                for act in self.expert_activation_history
            ],
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def load_data(self, filepath: str):

        import json

        with open(filepath, 'r') as f:
            data = json.load(f)

        self.task_names = data.get('task_names', [])
        self.mode_names = data.get('mode_names', [])
        self.router_gate_history = data.get('router_gate_history', [])
        self.gate_value_history = data.get('gate_value_history', [])
        self.frozen_experts_history = data.get('frozen_experts_history', [])
        self.expert_activation_history = data.get('expert_activation_history', [])

def create_demo_visualizations(save_dir: str = './visualization_demo'):

    import random

    viz = CMoEVisualizer(num_experts=20, num_tasks=8, save_dir=save_dir)

    task_sequence = ['masc', 'mate', 'mner', 'mabsa', 'masc', 'mate', 'mner', 'mabsa']
    mode_sequence = ['text_only'] * 4 + ['multimodal'] * 4

    frozen_experts = []

    for step, (task, mode) in enumerate(zip(task_sequence, mode_sequence)):

        active_gates = {
            'masc': task == 'masc',
            'mate': task == 'mate',
            'mner': task == 'mner',
            'mabsa': task == 'mabsa',
        }
        viz.record_task_start(task, mode, active_gates)

        expert_activations = {}

        task_expert_offset = {'masc': 0, 'mate': 5, 'mner': 10, 'mabsa': 15}
        offset = task_expert_offset.get(task, 0)

        for i in range(20):

            if offset <= i < offset + 4:
                base_rate = 0.3 + random.random() * 0.5
            else:
                base_rate = random.random() * 0.1
            expert_activations[f'expert_{i}'] = base_rate

        if mode == 'text_only':
            gate_value = 0.1 + step * 0.02
        else:
            gate_value = 0.3 + (step - 4) * 0.1

        if step > 0:
            new_frozen = [f'expert_{offset + k}' for k in range(min(2, step))]
            frozen_experts.extend([e for e in new_frozen if e not in frozen_experts])

        viz.record_task_end(task, expert_activations, gate_value, frozen_experts.copy())

    figures = viz.plot_all(save_prefix='demo')

    return viz, figures

if __name__ == '__main__':

    viz, figures = create_demo_visualizations()
    print(f"Generated {len(figures)} figures")
    for name, fig in figures.items():
        print(f"  - {name}")
    plt.show()
