import React, { useState, useEffect, useId } from 'react';
import DeviceSelector from './DeviceSelector';
import HistoryPanel from './HistoryPanel';
import BasketPanel from './BasketPanel';
import JobHistoryManager from '../utils/JobHistoryManager';
import { DEVICE_PARAMS, calculateQPUSeconds } from '../utils/ResourceEstimatorModel';
import { formatQPUTime } from '../utils/formatQPUTime';
import { BUTTON_PRIMARY, BUTTON_SUCCESS, HIGHLIGHT, PANEL, PANEL_TITLE } from './classes';

const ParameterInput = ({ label, value, onChange, hint, error, disabled = false }) => {
	const id = useId();

	// Handle the input change to allow empty values
	const handleInputChange = (e) => {
		const inputValue = e.target.value;
		if (inputValue === '') {
			// Allow empty strings
			onChange('');
		} else {
			const numValue = parseInt(inputValue, 10);
			if (!isNaN(numValue)) {
				onChange(numValue);
			}
		}
	};

	return (
		<div className="min-w-48 flex-[1_0_40%]">
			<label htmlFor={id} className={`mb-1.5 block font-medium ${disabled ? 'text-on-surface-disabled' : 'text-on-surface'}`}>{label}</label>
			<input
				id={id}
				type="text"
				inputMode="numeric"
				value={value}
				onChange={handleInputChange}
				className={`block w-full border bg-surface px-3 py-2 text-on-surface disabled:cursor-not-allowed disabled:bg-surface-muted disabled:text-on-surface-disabled ${error ? 'border-error outline-1 outline-error' : 'border-border'}`}
				placeholder="Enter value"
				disabled={disabled}
				aria-invalid={error ? true : undefined}
				aria-describedby={`${id}-note`}
			/>
			{error
				? <span id={`${id}-note`} className="mt-1 block text-sm font-medium text-on-surface-error">{error}</span>
				: hint && <span id={`${id}-note`} className="mt-1 block text-sm text-on-surface-muted">{hint}</span>}
		</div>
	);
};

const ResourceEstimator = () => {
	const [selectedDevice, setSelectedDevice] = useState('vtt-q50');
	const [formData, setFormData] = useState({
		batches: 1,
		shots: 1000,
		qubits: 5
	});

	const [estimatedQPU, setEstimatedQPU] = useState(null);
	const [history, setHistory] = useState([]);
	const [basket, setBasket] = useState([]);
	const [validationErrors, setValidationErrors] = useState({});

	// Load history and basket from localStorage on component mount
	useEffect(() => {
		setHistory(JobHistoryManager.loadHistory());
		setBasket(JobHistoryManager.loadBasket());
	}, []);

	// Re-validate qubits when device changes
	useEffect(() => {
		if (formData.qubits) {
			validateField('qubits', formData.qubits);
		}
	}, [selectedDevice]);

	const validateField = (field, value) => {
		const numValue = parseInt(value, 10);
		const newErrors = { ...validationErrors };

		if (field === 'qubits') {
			const deviceConfig = DEVICE_PARAMS[selectedDevice];
			if (value === '' || value === undefined || value === null) {
				newErrors.qubits = 'Qubits is required';
			} else if (numValue < 1) {
				newErrors.qubits = 'Must be at least 1 qubit';
			} else if (deviceConfig.max_qubits && numValue > deviceConfig.max_qubits) {
				newErrors.qubits = `${deviceConfig.name} supports max ${deviceConfig.max_qubits} qubits`;
			} else {
				delete newErrors.qubits;
			}
		} else {
			// Validate other fields for positive values
			if (value === '' || value === undefined || value === null) {
				newErrors[field] = 'This field is required';
			} else if (numValue < 1) {
				newErrors[field] = 'Must be a positive integer';
			} else {
				delete newErrors[field];
			}
		}

		setValidationErrors(newErrors);
	};

	const handleInputChange = (field, value) => {
		console.log(`Updating ${field} to ${value}`);
		setFormData(prevState => ({
			...prevState,
			[field]: value
		}));
		validateField(field, value);
	};

	const calculateQPU = () => {
		// Validate all fields first
		const requiredFields = ['batches', 'shots', 'qubits'];
		requiredFields.forEach(field => validateField(field, formData[field]));

		// Check if there are any validation errors
		const hasErrors = Object.keys(validationErrors).length > 0 ||
			requiredFields.some(field => formData[field] === '' || formData[field] === undefined || formData[field] === null);

		if (hasErrors) {
			return;
		}

		// Convert any string values to numbers
		const numericFormData = {
			batches: parseInt(formData.batches, 10),
			shots: parseInt(formData.shots, 10),
			qubits: parseInt(formData.qubits, 10)
		}

		// Calculate QPU seconds using our model
		const qpuSeconds = calculateQPUSeconds(selectedDevice, numericFormData);
		setEstimatedQPU(qpuSeconds);

		// Create estimation object
		const estimation = {
			device: selectedDevice,
			deviceName: DEVICE_PARAMS[selectedDevice].name,
			params: { ...numericFormData },
			qpuSeconds: qpuSeconds,
		};

		// Add to history and update state
		const updatedHistory = JobHistoryManager.addToHistory(estimation);
		setHistory(updatedHistory);
	};

	// Add an estimation to the basket
	const handleAddToBasket = (estimation) => {
		const updatedBasket = JobHistoryManager.addToBasket(estimation);
		setBasket(updatedBasket);
	};

	// Remove an estimation from the basket
	const handleRemoveFromBasket = (index) => {
		const updatedBasket = JobHistoryManager.removeFromBasket(index);
		setBasket(updatedBasket);
	};

	// Clear the basket
	const handleClearBasket = () => {
		const emptyBasket = JobHistoryManager.clearBasket();
		setBasket(emptyBasket);
	};

	// Clear the history
	const handleClearHistory = () => {
		if (confirm('Are you sure you want to clear all estimation history?')) {
			const emptyHistory = JobHistoryManager.clearHistory();
			setHistory(emptyHistory);
		}
	};

	return (
		<div className="grid grid-cols-1 gap-4 @3xl:grid-cols-[minmax(0,2fr)_minmax(300px,1fr)]">
			{/* Left column with estimator form */}
			<div className="flex min-w-0 flex-col gap-4">
				<DeviceSelector
					selectedDevice={selectedDevice}
					onDeviceSelect={setSelectedDevice}
				/>

				<section className={PANEL}>
					<h3 className={`${PANEL_TITLE} mb-4`}>Input Parameters</h3>

					<div className="flex flex-wrap gap-x-4 gap-y-3">
						<ParameterInput
							label="Circuits in Batch"
							value={formData.batches}
							onChange={(value) => handleInputChange('batches', value)}
							error={validationErrors.batches}
						/>

						<ParameterInput
							label="Shots per Circuit"
							value={formData.shots}
							onChange={(value) => handleInputChange('shots', value)}
							error={validationErrors.shots}
						/>

						<ParameterInput
							label="Number of Qubits"
							value={formData.qubits}
							onChange={(value) => handleInputChange('qubits', value)}
							hint={`Max: ${DEVICE_PARAMS[selectedDevice].max_qubits} qubits`}
							error={validationErrors.qubits}
						/>

					</div>

					<div className="mt-5">
						<button
							type="button"
							onClick={calculateQPU}
							className={BUTTON_PRIMARY}
						>
							Calculate QPU Estimate
						</button>
					</div>
				</section>

				{estimatedQPU !== null && (
					<section className={PANEL} aria-live="polite">
						<h3 className={`${PANEL_TITLE} mb-3`}>Estimate</h3>
						<div className={`${HIGHLIGHT} inline-block px-6 py-3`}>
							<div className="mb-1">
								Estimated {formatQPUTime(estimatedQPU).unit}
							</div>
							<div className="text-[2.1rem] leading-tight font-bold tabular-nums">
								{formatQPUTime(estimatedQPU).value}
							</div>
						</div>

						<div className="mt-4">
							<button
								type="button"
								onClick={() => handleAddToBasket({
									device: selectedDevice,
									deviceName: DEVICE_PARAMS[selectedDevice].name,
									params: { ...formData },
									qpuSeconds: estimatedQPU,
									id: Date.now(),
									timestamp: new Date().toISOString()
								})}
								className={BUTTON_SUCCESS}
							>
								Add to Basket
							</button>
						</div>
					</section>
				)}
			</div>

			<div className="flex min-w-0 flex-col gap-4">
				<BasketPanel
					basket={basket}
					onRemoveFromBasket={handleRemoveFromBasket}
					onClearBasket={handleClearBasket}
				/>

				<HistoryPanel
					history={history}
					onAddToBasket={handleAddToBasket}
					onClearHistory={handleClearHistory}
				/>
			</div>
		</div>
	);
};

export default ResourceEstimator;
