import React from 'react';
import { formatQPUTime, toQPUHours } from '../utils/formatQPUTime';
import { CHIP, CHIP_DEVICE, CHIPS, EMPTY, HIGHLIGHT, ITEM, ITEM_TITLE, PANEL, PANEL_TITLE, SMALL_BUTTON, SMALL_BUTTON_DANGER } from './classes';

const BasketPanel = ({ basket, onRemoveFromBasket, onClearBasket }) => {
	// Per-device QPU hours totals
	const deviceTotals = basket.reduce((acc, item) => {
		const key = item.deviceName || 'Unknown Device';
		acc[key] = (acc[key] || 0) + parseFloat(item.qpuSeconds);
		return acc;
	}, {});

	return (
		<section className={`${PANEL} max-h-[21rem] overflow-y-auto`}>
			<h3 className={`${PANEL_TITLE} mb-2`}>Job Basket</h3>

			{basket.length === 0 ? (
				<p className={EMPTY}>No jobs in basket</p>
			) : (
				<>
					{basket.map((item, index) => (
						<div key={item.id || index} className={ITEM}>
							<div className="flex items-center justify-between gap-2">
								<h4 className={ITEM_TITLE}>
									Job {index + 1} - {item.deviceName || 'Unknown Device'}
								</h4>
								<button
									type="button"
									className={SMALL_BUTTON_DANGER}
									onClick={() => onRemoveFromBasket(index)}
								>
									Remove
								</button>
							</div>

							<div className={CHIPS}>
								<span className={CHIP_DEVICE}>Device: {item.deviceName}</span>
								<span className={CHIP}>C: {item.params.batches}</span>
								<span className={CHIP}>S: {item.params.shots}</span>
								<span className={CHIP}>Q: {item.params.qubits}</span>
								<span className={CHIP_DEVICE}>{formatQPUTime(item.qpuSeconds).label}</span>
							</div>
						</div>
					))}

					<div className="mt-1 flex flex-wrap items-center justify-between gap-3 border-t-2 border-border pt-3">
						<div className={`${HIGHLIGHT} px-4 py-3`}>
							<div className="mb-2 text-sm font-medium">
								QPU Hours per Device
							</div>
							{Object.entries(deviceTotals).map(([deviceName, totalSeconds]) => (
								<div key={deviceName} className="mb-1 flex justify-between gap-6">
									<span>{deviceName} QPU hours:</span>
									<span className="font-bold tabular-nums">{toQPUHours(totalSeconds)}</span>
								</div>
							))}
						</div>

						<button
							type="button"
							className={SMALL_BUTTON}
							onClick={onClearBasket}
						>
							Clear Basket
						</button>
					</div>
				</>
			)}
		</section>
	);
};

export default BasketPanel;
